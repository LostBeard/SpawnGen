using System.Numerics;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.ML;

// Ported from torchsde 0.2.6 (torchsde/_brownian/brownian_interval.py and derived.py; Copyright 2020 Google LLC, Apache License 2.0,
// https://github.com/google-research/torchsde) and from NumPy's SeedSequence (numpy/random/bit_generator.pyx; Copyright (c) 2005-2025 NumPy
// Developers, BSD 3-Clause). Only what a BrownianTree (halfway tree, no Levy area) needs; checked value for value against both libraries
// (tests/SpawnGen.Nodes.Tests/Fixtures/brownian, BrownianTreeTests).

/// <summary>NumPy's SeedSequence: entropy + spawn key hashed into a pool of 32-bit words, from which seeds are generated.</summary>
public sealed class SeedSequence
{
    const uint InitA = 0x43b0d7e5, MultA = 0x931e8875, InitB = 0x8b51f9dd, MultB = 0x58f38ded, MixMultL = 0xca01f9dd, MixMultR = 0x4973f715;
    const int XShift = 16;
    readonly uint[] _pool;

    public SeedSequence(BigInteger entropy, IReadOnlyList<BigInteger>? spawnKey = null, int poolSize = 4)
    {
        if (poolSize < 4) throw new ArgumentOutOfRangeException(nameof(poolSize), "NumPy requires a pool of at least 4 words.");
        var run = Words(entropy);
        var spawn = (spawnKey ?? []).SelectMany(Words).ToList();
        if (spawn.Count > 0 && run.Count < poolSize) run.AddRange(new uint[poolSize - run.Count]);
        var entropyArray = run.Concat(spawn).ToArray();
        _pool = new uint[poolSize];
        uint hashConst = InitA;
        uint HashMix(uint value)
        {
            value ^= hashConst;
            hashConst *= MultA;
            value *= hashConst;
            value ^= value >> XShift;
            return value;
        }
        static uint Mix(uint x, uint y)
        {
            uint result = MixMultL * x - MixMultR * y;
            return result ^ (result >> XShift);
        }
        for (int i = 0; i < poolSize; i++) _pool[i] = HashMix(i < entropyArray.Length ? entropyArray[i] : 0u);
        for (int src = 0; src < poolSize; src++)
            for (int dst = 0; dst < poolSize; dst++)
                if (src != dst) _pool[dst] = Mix(_pool[dst], HashMix(_pool[src]));
        for (int src = poolSize; src < entropyArray.Length; src++)
            for (int dst = 0; dst < poolSize; dst++) _pool[dst] = Mix(_pool[dst], HashMix(entropyArray[src]));
    }

    /// <summary>NumPy's coercion of a non-negative integer to little-endian 32-bit words (0 is one word).</summary>
    static List<uint> Words(BigInteger value)
    {
        if (value.Sign < 0) throw new ArgumentOutOfRangeException(nameof(value), "SeedSequence takes non-negative integers.");
        var words = new List<uint>();
        do { words.Add((uint)(value & uint.MaxValue)); value >>= 32; } while (value > 0);
        return words;
    }

    /// <summary>generate_state(n) as uint32 words.</summary>
    public uint[] GenerateState(int n)
    {
        uint hashConst = InitB;
        var state = new uint[n];
        for (int i = 0; i < n; i++)
        {
            uint v = _pool[i % _pool.Length];
            v ^= hashConst;
            hashConst *= MultB;
            v *= hashConst;
            v ^= v >> XShift;
            state[i] = v;
        }
        return state;
    }
}

/// <summary>
/// torchsde's BrownianTree (a BrownianInterval with the halfway tree, tol 1e-6, pool 24, no Levy area) over [t0, t1] for a float32 tensor of
/// <c>size</c> values: the sample path depends only on the entropy, never on the order of the queries. <see cref="Increment"/> is
/// W(tb) - W(ta). The arithmetic is float32 where torch's tensors are (scalars rounded to float first), double where torch's are Python floats.
/// </summary>
public sealed class BrownianTree
{
    sealed class Interval(BrownianTree top, double start, double end, Interval? parent, bool isLeft)
    {
        public readonly double Start = top.Round(start), End = top.Round(end);
        public readonly Interval? Parent = parent;
        public readonly bool IsLeft = isLeft;
        public double? Mid;
        public BigInteger SpawnKey;
        public int Depth;
        public uint WSeed;
        public Interval? Left, Right;
        public float[]? W;   // the increment over [Start, End], once computed (torchsde's cache)
    }

    readonly BigInteger _entropy;
    readonly int _size, _poolSize;
    readonly int _ndigits;
    readonly Interval _root;
    Interval _last;

    public BrownianTree(double t0, double t1, BigInteger entropy, int size, double tol = 1e-6, int poolSize = 24)
    {
        if (t0 > t1) throw new ArgumentException($"Initial time {t0} should be less than terminal time {t1}.");
        _entropy = entropy;
        _size = size;
        _poolSize = poolSize;
        _ndigits = -(int)Math.Log10(tol);   // Python's -int(math.log10(tol)): truncates toward zero
        _root = new Interval(this, t0, t1, null, false) { SpawnKey = 0, Depth = 0 };
        var state = new SeedSequence(entropy, null, poolSize).GenerateState(3);
        var w = TorchRandom.Randn(state[0], size);
        float scale = (float)Math.Sqrt(t1 - t0);
        for (int i = 0; i < size; i++) w[i] *= scale;
        _root.W = w;
        _last = _root;
    }

    public double Start => _root.Start;
    public double End => _root.End;

    /// <summary>
    /// Python's round(x, ndigits): the EXACT binary value of x rounded half to even at the ndigits-th decimal, then the nearest double. (A
    /// 17-digit decimal of x can sit exactly on a midpoint the binary value is just below or above: 0.1984375 is one, a split point of the tree,
    /// and rounding it the wrong way moved a whole subtree by 1e-6.)
    /// </summary>
    double Round(double x)
    {
        if (double.IsNaN(x) || double.IsInfinity(x) || x == 0) return x;
        long bits = BitConverter.DoubleToInt64Bits(x);
        bool negative = bits < 0;
        int exponent = (int)((bits >> 52) & 0x7FF);
        long fraction = bits & 0xFFFFFFFFFFFFFL;
        BigInteger mantissa = exponent == 0 ? fraction : fraction | (1L << 52);
        int e2 = (exponent == 0 ? 1 : exponent) - 1075;   // x = mantissa * 2^e2
        // scaled = x * 10^n = num / den exactly
        BigInteger num = mantissa * BigInteger.Pow(10, _ndigits), den = BigInteger.One;
        if (e2 >= 0) num <<= e2; else den <<= -e2;
        var q = BigInteger.DivRem(num, den, out var rem);
        int cmp = (2 * rem).CompareTo(den);
        if (cmp > 0 || (cmp == 0 && !q.IsEven)) q += 1;
        // Python returns the double nearest q / 10^n: q and 10^n are exact doubles here (q < 2^53), so one IEEE division rounds it correctly.
        double r = (double)q / Math.Pow(10, _ndigits);
        return negative ? -r : r;
    }

    /// <summary>W(tb) - W(ta) for t0 &lt;= ta &lt;= tb &lt;= t1 (clamped into the interval as torchsde does).</summary>
    public float[] Increment(double ta, double tb)
    {
        ta = Math.Clamp(ta, _root.Start, _root.End);
        tb = Math.Clamp(tb, _root.Start, _root.End);
        if (ta > tb) throw new InvalidOperationException($"Query times ta={ta} and tb={tb} must respect ta <= tb.");
        if (ta == tb) return new float[_size];
        var intervals = new List<Interval>();
        Loc(_last, Round(ta), Round(tb), intervals);
        _last = intervals[^1];
        var w = (float[])IncrementOf(intervals[0]).Clone();
        for (int k = 1; k < intervals.Count; k++)
        {
            var wi = IncrementOf(intervals[k]);
            for (int i = 0; i < w.Length; i++) w[i] += wi[i];
        }
        return w;
    }

    void Loc(Interval node, double ta, double tb, List<Interval> output)
    {
        while (true)
        {
            if (ta < node.Start || tb > node.End) { node = node.Parent!; continue; }
            if (ta == node.Start && tb == node.End) { output.Add(node); return; }
            if (node.Mid is null)
            {
                if (ta == node.Start) { Split(node, tb); node = node.Left!; continue; }
                Split(node, ta);
                node = node.Right!;
                continue;
            }
            double mid = node.Mid.Value;
            if (tb <= mid) { node = node.Left!; continue; }
            if (ta >= mid) { node = node.Right!; continue; }
            Loc(node.Left!, ta, mid, output);
            node = node.Right!;
            ta = mid;
        }
    }

    void Split(Interval node, double midway)
    {
        // The halfway tree: always split at the (rounded) middle, then go on toward the asked point.
        while (true)
        {
            SplitExact(node, 0.5 * (node.End + node.Start));
            if (midway > node.Mid!.Value) node = node.Right!;
            else if (midway < node.Mid.Value) node = node.Left!;
            else return;
            if (node.Mid is not null) return;   // torchsde only splits a child that has no children yet (it never has: fresh)
        }
    }

    void SplitExact(Interval node, double midway)
    {
        node.Mid = Round(midway);
        if (node.Parent is { } parent)
        {
            node.SpawnKey = 2 * parent.SpawnKey + (node.IsLeft ? 0 : 1);
            node.Depth = parent.Depth + 1;
        }
        else
        {
            node.SpawnKey = 0;
            node.Depth = 0;
        }
        var state = new SeedSequence(_entropy, [node.SpawnKey, node.Depth], _poolSize).GenerateState(4);
        node.WSeed = state[0];
        node.Left = new Interval(this, node.Start, midway, node, true);
        node.Right = new Interval(this, midway, node.End, node, false);
    }

    float[] IncrementOf(Interval node)
    {
        if (node.W is { } known) return known;
        var parent = node.Parent!;
        var w = IncrementOf(parent);
        double hReciprocal = 1 / (parent.End - parent.Start);
        double leftDiff = parent.Mid!.Value - parent.Start, rightDiff = parent.End - parent.Mid.Value;
        double var = leftDiff * rightDiff * hReciprocal;
        var noise = TorchRandom.Randn(parent.WSeed, _size);
        float l = (float)leftDiff, h = (float)hReciprocal, std = (float)Math.Sqrt(var);
        var result = new float[_size];
        for (int i = 0; i < _size; i++)
        {
            float mean = l * w[i] * h;              // (left_diff * W) * h_reciprocal: two float32 multiplies
            float leftW = mean + std * noise[i];
            result[i] = node.IsLeft ? leftW : w[i] - leftW;
        }
        return node.W = result;
    }
}

using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.ML;

// Written clean-room (docs/CLEANROOM.md). The k-diffusion samplers here follow Katherine Crowson's k-diffusion (MIT, see THIRD-PARTY-NOTICES.md)
// and its papers: Karras et al. 2022 (Euler, Heun, churn), Lu et al. 2022 (DPM-Solver, DPM-Solver++ 2S / 2M / SDE), the linear multistep method.
// Draw order, call counts and last-step details were fitted to Fixtures/sampling/reference.json (ComfyUI's samplers on a stand-in denoiser with
// recorded noise). The rest of the samplers are in SamplersAdvanced.cs.

/// <summary>The samplers: each runs a denoiser from the first sigma down the schedule.</summary>
public static partial class Samplers
{
    /// <summary>The sampler names, in ComfyUI's order.</summary>
    public static readonly string[] Names =
    [
        "euler", "euler_cfg_pp", "euler_ancestral", "euler_ancestral_cfg_pp", "heun", "heunpp2", "exp_heun_2_x0", "exp_heun_2_x0_sde", "dpm_2",
        "dpm_2_ancestral", "lms", "dpm_fast", "dpm_adaptive", "dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp", "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m",
        "dpmpp_2m_cfg_pp", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun", "dpmpp_2m_sde_heun_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu", "ddpm",
        "lcm", "ipndm", "ipndm_v", "deis", "cfgpp_ud10_ab", "res_multistep", "res_multistep_cfg_pp", "res_multistep_ancestral",
        "res_multistep_ancestral_cfg_pp", "gradient_estimation", "gradient_estimation_cfg_pp", "er_sde", "seeds_2", "seeds_3", "sa_solver",
        "sa_solver_pece", "ddim", "uni_pc", "uni_pc_bh2",
    ];

    /// <summary>The "alternative" Euler CFG++ of SamplerEulerCFGpp (not in the sampler list).</summary>
    public const string EulerPP = "euler_pp";

    /// <summary>Samplers that KSampler runs one step longer with the penultimate sigma dropped.</summary>
    public static bool DiscardsPenultimateSigma(string sampler) => sampler is "dpm_2" or "dpm_2_ancestral" or "uni_pc" or "uni_pc_bh2";

    /// <summary>The CFG++ samplers, which read the unconditional estimate.</summary>
    public static bool UsesUncond(string sampler) => sampler.EndsWith("_cfg_pp", StringComparison.Ordinal) || sampler is "cfgpp_ud10_ab" or EulerPP;

    /// <summary>
    /// Samplers that need the negative evaluated even at cfg 1: the CFG++ ones, except cfgpp_ud10_ab, which lets cfg 1 skip it and then uses the
    /// guided estimate in its place (measured).
    /// </summary>
    public static bool DisablesCfg1Optimization(string sampler) => UsesUncond(sampler) && sampler != "cfgpp_ud10_ab";

    /// <summary>The denoiser: the denoised estimate of <paramref name="x"/> at <paramref name="sigma"/>.</summary>
    public delegate Task<float[]> DenoiseFn(float[] x, float sigma);

    /// <summary>
    /// A seeded source of standard normal draws, one per call, each the size of a picture (PyTorch's CPU generator: the draws continue one
    /// stream). A batch shares the stream: draw i is the slice of the i-th whole-batch draw.
    /// </summary>
    public class NoiseSource
    {
        readonly TorchRandom? _random;
        readonly int _size, _batch, _index;
        readonly List<float[]> _draws = [];
        int _next;

        public NoiseSource(int seed, int channels, int height, int width) : this(seed, 1, 0, channels, height, width) { }

        internal NoiseSource(long seed, int batch, int index, int channels, int height, int width)
        {
            Seed = seed;
            _size = channels * height * width;
            _batch = Math.Max(batch, 1);
            _index = index;
            if (_size > 0) _random = new TorchRandom(seed);
        }

        /// <summary>Draw <paramref name="index"/> (0 based).</summary>
        public virtual float[] At(int index)
        {
            while (_draws.Count <= index)
            {
                var all = _random!.Randn(_size * _batch);
                _draws.Add(_batch == 1 ? all : all.AsSpan(_index * _size, _size).ToArray());
            }
            return _draws[index];
        }

        /// <summary>The next draw.</summary>
        public float[] Next() => At(_next++);

        /// <summary>The seed of this stream, the batch it is a slice of, its picture's index and size.</summary>
        internal long Seed { get; }

        /// <summary>
        /// The SDE samplers' Brownian tree entropy: the NOISE seed, where the step-noise stream is seeded with seed + 1 (measured, run 9: the
        /// tree with the seed lands on ComfyUI's dpmpp_2m_sde / 3m_sde / sde inputs, with seed + 1 it is O(1) off). Defaults to this stream's seed.
        /// </summary>
        public long? BrownianSeed { get; init; }
        internal int Batch => _batch;
        internal int Index => _index;
        internal int Size => _size;
    }

    /// <summary>
    /// The SDE samplers' noise (k-diffusion's BrownianTreeNoiseSampler over torchsde's BrownianTree, <see cref="BrownianTree"/>): one tree over
    /// [sigma_min, sigma_max] of the whole batch, seeded with the noise seed (<see cref="NoiseSource.BrownianSeed"/>); <see cref="Increment"/> is (W(next) - W(sigma)) /
    /// sqrt(|next - sigma|), a standard normal draw that is the same however the steps query it. Times are float32, as ComfyUI's sigmas are.
    /// </summary>
    internal sealed class BrownianNoise
    {
        readonly BrownianTree _tree;
        readonly NoiseSource _source;

        public BrownianNoise(NoiseSource source, double sigmaMin, double sigmaMax)
        {
            _source = source;
            double lo = (float)Math.Min(sigmaMin, sigmaMax), hi = (float)Math.Max(sigmaMin, sigmaMax);
            _tree = new BrownianTree(lo, hi, source.BrownianSeed ?? source.Seed, source.Size * source.Batch);
        }

        /// <summary>For a sampler's schedule: the smallest nonzero and the largest sigma, as k-diffusion takes them.</summary>
        public static BrownianNoise For(Run run, double[] s) => new(run.Noise, s.Where(v => v > 0).Min(), Math.Max(s.Max(), run.ScheduleMax));

        /// <summary>The normalised increment (W(next) - W(sigma)) / sqrt(|next - sigma|): a standard normal draw.</summary>
        public float[] Increment(double sigma, double sigmaNext)
        {
            float t0 = (float)sigma, t1 = (float)sigmaNext;
            var w = t0 <= t1 ? _tree.Increment(t0, t1) : _tree.Increment(t1, t0);
            float sign = t0 <= t1 ? 1 : -1, scale = MathF.Sqrt(MathF.Abs(t1 - t0));
            int size = _source.Size, offset = _source.Batch == 1 ? 0 : _source.Index * size;
            var r = new float[size];
            for (int i = 0; i < size; i++) r[i] = w[offset + i] * sign / scale;
            return r;
        }
    }

    /// <summary>What a sampler works with: the denoiser (counting calls), the noise, the callbacks and the options.</summary>
    internal sealed class Run(DenoiseFn model, NoiseSource noise, Action<int>? onStep, CancellationToken ct, Func<GuidanceOutput?>? uncond,
        SamplerOptions options, ModelSampling sampling, Func<float[], Task>? onDenoised)
    {
        public NoiseSource Noise { get; } = noise;
        public SamplerOptions Options { get; } = options;
        /// <summary>
        /// The schedule's largest sigma before the flow first-sigma offset (<see cref="OffsetsFirstSigma"/>): the Brownian tree spans the schedule
        /// as given (measured, run 9: a tree to the offset sigma left the SDE samplers' noise 7e-3 off ComfyUI's), while the first step moves.
        /// </summary>
        public double ScheduleMax { get; set; }
        public ModelSampling Sampling { get; } = sampling;
        public CancellationToken Token { get; } = ct;

        public Task<float[]> Denoise(float[] x, double sigma) => model(x, (float)sigma);

        /// <summary>The unconditional estimate of the last prediction (zeros when there was none: a CFG++ sampler then acts like its plain form).</summary>
        public float[] Uncond(float[] denoised) => uncond?.Invoke() is { } u ? u.UncondDenoised : denoised;

        /// <summary>The unconditional estimate when one was evaluated, else the guided one.</summary>
        public float[] UncondOrDenoised(float[] denoised) => uncond?.Invoke() is { HasUncond: true } u ? u.UncondDenoised : denoised;

        public Task Callback(float[] denoised) => onDenoised?.Invoke(denoised) ?? Task.CompletedTask;

        public void Step(int i) => onStep?.Invoke(i + 1);

        public void Check() => Token.ThrowIfCancellationRequested();

        public double Eta(double fallback = 1.0) => Options.Eta ?? fallback;
        public double SNoise => Options.SNoise ?? 1.0;
    }

    /// <summary>
    /// Runs <paramref name="sampler"/> from <paramref name="x"/> (already noised to the first sigma) down <paramref name="sigmas"/>.
    /// <paramref name="onStep"/> gets 1, 2, ... after each step, <paramref name="onDenoised"/> each step's denoised estimate.
    /// </summary>
    public static async Task<float[]> RunAsync(string sampler, float[] x, float[] sigmas, DenoiseFn model, NoiseSource noise, Action<int>? onStep = null,
        CancellationToken ct = default, Func<GuidanceOutput?>? uncond = null, SamplerOptions? options = null, ModelSampling? sampling = null,
        Func<float[], Task>? onDenoised = null)
    {
        if (!Names.Contains(sampler) && sampler != EulerPP)
            throw new ArgumentException($"Unknown sampler '{sampler}'. Known: {string.Join(", ", Names)}.", nameof(sampler));
        ct.ThrowIfCancellationRequested();
        var run = new Run(model, noise, onStep, ct, uncond, options ?? new SamplerOptions(), sampling ?? DefaultSampling.Value, onDenoised);
        x = (float[])x.Clone();
        if (sigmas.Length < 2) return x;
        var s = sigmas.Select(v => (double)v).ToArray();
        // A flow model's schedule starting at sigma 1 (where the log-SNR these samplers step in is infinite): they take their first step from the
        // model's sigma at percent 1e-4 instead, x staying as noised at 1. Measured with ComfyUI (2026-11-28, Anima runs 7 and 8, every sampler on
        // sigmas 1, 0.5, 0): exactly these 15 moved the first model call to 0.99996668 (shift 3), 0.9999 (shift 1) and 0.99998333 (shift 6); the
        // other 30 called the model at 1.
        run.ScheduleMax = s.Max();
        // float32 like every sigma of ComfyUI's schedule tensor: next to 1 the log-SNR turns 1 - sigma's last bits into a different midpoint
        // (measured, run 9: dpmpp_sde's midpoint 0.99425936 from the double against ComfyUI's 0.9942608 from the float).
        if (OffsetsFirstSigma.Contains(sampler) && run.Sampling.IsConst && s[0] >= 1) s[0] = (float)run.Sampling.PercentToSigma(1e-4);
        return sampler switch
        {
            "euler" or "ddim" => await Euler(run, x, s),
            "euler_ancestral" => await EulerAncestral(run, x, s, cfgPP: false),
            "euler_ancestral_cfg_pp" => await EulerAncestral(run, x, s, cfgPP: true),
            "heun" => await Heun(run, x, s),
            "dpm_2" => await Dpm2(run, x, s),
            "dpm_2_ancestral" => await Dpm2Ancestral(run, x, s),
            "lms" => await Lms(run, x, s, run.Options.Order ?? 4),
            "dpm_fast" => await DpmFast(run, x, s),
            "dpm_adaptive" => await DpmAdaptive(run, x, s),
            "dpmpp_2s_ancestral" => await Dpmpp2SAncestral(run, x, s, cfgPP: false),
            "dpmpp_2s_ancestral_cfg_pp" => await Dpmpp2SAncestral(run, x, s, cfgPP: true),
            "dpmpp_sde" or "dpmpp_sde_gpu" => await DpmppSde(run, x, s),
            "dpmpp_2m" => await Dpmpp2M(run, x, s, cfgPP: false),
            "dpmpp_2m_cfg_pp" => await Dpmpp2M(run, x, s, cfgPP: true),
            "dpmpp_2m_sde" or "dpmpp_2m_sde_gpu" => await Dpmpp2MSde(run, x, s, run.Options.SolverType ?? "midpoint"),
            "dpmpp_2m_sde_heun" or "dpmpp_2m_sde_heun_gpu" => await Dpmpp2MSde(run, x, s, run.Options.SolverType ?? "heun"),
            "dpmpp_3m_sde" or "dpmpp_3m_sde_gpu" => await Dpmpp3MSde(run, x, s),
            _ => await RunAdvanced(sampler, run, x, s),
        };
    }

    static readonly Lazy<ModelSampling> DefaultSampling = new(() => new ModelSampling(ModelSigmas.LinearSchedule(), PredictionType.Eps));

    /// <summary>The samplers that run a flow model's first step from the sigma at percent 1e-4 when the schedule starts at 1 (see <see cref="RunAsync"/>).</summary>
    public static readonly IReadOnlySet<string> OffsetsFirstSigma = new HashSet<string>(StringComparer.Ordinal)
    {
        "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun", "dpmpp_2m_sde_heun_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu",
        "er_sde", "exp_heun_2_x0", "exp_heun_2_x0_sde", "sa_solver", "sa_solver_pece", "seeds_2", "seeds_3",
    };

    // ---- array helpers (float32 like the tensors they stand for) ----

    public static float[] Subtract(float[] a, float[] b)
    {
        var r = new float[a.Length];
        for (int i = 0; i < r.Length; i++) r[i] = a[i] - b[i];
        return r;
    }

    /// <summary>a ca + b cb.</summary>
    public static float[] LinCombine(float[] a, double ca, float[] b, double cb)
    {
        float fa = (float)ca, fb = (float)cb;
        var r = new float[a.Length];
        for (int i = 0; i < r.Length; i++) r[i] = a[i] * fa + b[i] * fb;
        return r;
    }

    /// <summary>Classifier-free guidance: uncond + (cond - uncond) scale.</summary>
    public static float[] Guide(float[] uncond, float[] cond, double scale)
    {
        float k = (float)scale;
        var r = new float[cond.Length];
        for (int i = 0; i < r.Length; i++) r[i] = uncond[i] + (cond[i] - uncond[i]) * k;
        return r;
    }

    /// <summary>The derivative (x - denoised) / sigma.</summary>
    static float[] ToD(float[] x, double sigma, float[] denoised)
    {
        float s = (float)sigma;
        var r = new float[x.Length];
        for (int i = 0; i < r.Length; i++) r[i] = (x[i] - denoised[i]) / s;
        return r;
    }

    /// <summary>x + d dt.</summary>
    static float[] Step(float[] x, float[] d, double dt)
    {
        float f = (float)dt;
        var r = new float[x.Length];
        for (int i = 0; i < r.Length; i++) r[i] = x[i] + d[i] * f;
        return r;
    }

    /// <summary>x + noise k (in place).</summary>
    static void AddNoise(float[] x, float[] noise, double k)
    {
        float f = (float)k;
        for (int i = 0; i < x.Length; i++) x[i] += noise[i] * f;
    }

    /// <summary>k-diffusion's ancestral split of a step: (sigma_down, sigma_up) with sigma_down^2 + sigma_up^2 = sigma_to^2.</summary>
    internal static (double Down, double Up) AncestralStep(double sigmaFrom, double sigmaTo, double eta = 1.0)
    {
        if (eta == 0) return (sigmaTo, 0);
        float from = (float)sigmaFrom, to = (float)sigmaTo;
        float up = MathF.Min(to, (float)eta * MathF.Sqrt(to * to * (from * from - to * to) / (from * from)));
        float down = MathF.Sqrt(to * to - up * up);
        return (down, up);
    }

    static float Log(double v) => MathF.Log((float)v);
    static float Exp(double v) => MathF.Exp((float)v);

    // ---- the k-diffusion samplers ----

    static async Task<float[]> Euler(Run run, float[] x, double[] s)
    {
        for (int i = 0; i < s.Length - 1; i++)
        {
            run.Check();
            var denoised = await run.Denoise(x, s[i]);
            var d = ToD(x, s[i], denoised);
            await run.Callback(denoised);
            x = Step(x, d, (float)s[i + 1] - (float)s[i]);
            run.Step(i);
        }
        return x;
    }

    static async Task<float[]> EulerAncestral(Run run, float[] x, double[] s, bool cfgPP)
    {
        double eta = run.Eta();
        for (int i = 0; i < s.Length - 1; i++)
        {
            run.Check();
            var denoised = await run.Denoise(x, s[i]);
            await run.Callback(denoised);
            if (run.Sampling.IsConst)
            {
                x = cfgPP ? FlowCfgPPAncestralStep(run, x, denoised, run.Uncond(denoised), s[i], s[i + 1], eta)
                    : await FlowAncestralStep(run, x, denoised, s[i], s[i + 1], eta, null);
                run.Step(i);
                continue;
            }
            var (down, up) = AncestralStep(s[i], s[i + 1], eta);
            if (cfgPP)
            {
                var u = run.Uncond(denoised);
                var d = ToD(x, s[i], u);
                x = Step(denoised, d, down);
            }
            else x = Step(x, ToD(x, s[i], denoised), down - (float)s[i]);
            if (s[i + 1] > 0) AddNoise(x, run.Noise.Next(), run.SNoise * up);
            run.Step(i);
        }
        return x;
    }

    static async Task<float[]> Heun(Run run, float[] x, double[] s)
    {
        for (int i = 0; i < s.Length - 1; i++)
        {
            run.Check();
            var denoised = await run.Denoise(x, s[i]);
            var d = ToD(x, s[i], denoised);
            await run.Callback(denoised);
            float dt = (float)s[i + 1] - (float)s[i];
            if (s[i + 1] == 0) x = Step(x, d, dt);
            else
            {
                var x2 = Step(x, d, dt);
                var denoised2 = await run.Denoise(x2, s[i + 1]);
                var d2 = ToD(x2, s[i + 1], denoised2);
                var dPrime = new float[d.Length];
                for (int k = 0; k < d.Length; k++) dPrime[k] = (d[k] + d2[k]) / 2;
                x = Step(x, dPrime, dt);
            }
            run.Step(i);
        }
        return x;
    }

    static async Task<float[]> Dpm2(Run run, float[] x, double[] s)
    {
        for (int i = 0; i < s.Length - 1; i++)
        {
            run.Check();
            var denoised = await run.Denoise(x, s[i]);
            var d = ToD(x, s[i], denoised);
            await run.Callback(denoised);
            if (s[i + 1] == 0) x = Step(x, d, (float)s[i + 1] - (float)s[i]);
            else
            {
                float mid = MathF.Exp(Lerp(Log(s[i]), Log(s[i + 1]), 0.5f));
                var x2 = Step(x, d, mid - (float)s[i]);
                var denoised2 = await run.Denoise(x2, mid);
                var d2 = ToD(x2, mid, denoised2);
                x = Step(x, d2, (float)s[i + 1] - (float)s[i]);
            }
            run.Step(i);
        }
        return x;
    }

    static async Task<float[]> Dpm2Ancestral(Run run, float[] x, double[] s)
    {
        double eta = run.Eta();
        for (int i = 0; i < s.Length - 1; i++)
        {
            run.Check();
            var denoised = await run.Denoise(x, s[i]);
            await run.Callback(denoised);
            if (run.Sampling.IsConst)
            {
                x = await FlowDpm2AncestralStep(run, x, denoised, s[i], s[i + 1], eta);
                run.Step(i);
                continue;
            }
            var (down, up) = AncestralStep(s[i], s[i + 1], eta);
            var d = ToD(x, s[i], denoised);
            if (down == 0) x = Step(x, d, down - (float)s[i]);
            else
            {
                float mid = MathF.Exp(Lerp(Log(s[i]), Log(down), 0.5f));
                var x2 = Step(x, d, mid - (float)s[i]);
                var denoised2 = await run.Denoise(x2, mid);
                var d2 = ToD(x2, mid, denoised2);
                x = Step(x, d2, (float)down - (float)s[i]);
            }
            if (s[i + 1] > 0) AddNoise(x, run.Noise.Next(), run.SNoise * up);
            run.Step(i);
        }
        return x;
    }

    /// <summary>torch.lerp's float formula (from the nearer end).</summary>
    static float Lerp(float a, float b, float w) => w < 0.5f ? a + w * (b - a) : b - (b - a) * (1 - w);

    /// <summary>The weight of derivative j in an order-<paramref name="order"/> linear multistep step from t[i] to t[i + 1] (the Lagrange basis integrated).</summary>
    public static double LinearMultistepCoeff(int order, double[] t, int i, int j)
    {
        if (order - 1 > i) throw new ArgumentException($"Order {order} is too high for step {i}.");
        double Basis(double tau)
        {
            double prod = 1;
            for (int k = 0; k < order; k++)
                if (k != j) prod *= (tau - t[i - k]) / (t[i - j] - t[i - k]);
            return prod;
        }
        return GaussLegendre(Basis, t[i], t[i + 1], Math.Max(order, 2));
    }

    /// <summary>The integral of <paramref name="f"/> over [a, b] by n-point Gauss-Legendre (exact for polynomials of degree 2n - 1).</summary>
    internal static double GaussLegendre(Func<double, double> f, double a, double b, int n)
    {
        double sum = 0, half = (b - a) / 2, mid = (a + b) / 2;
        for (int k = 1; k <= n; k++)
        {
            // Newton's method on P_n from the Chebyshev-like first guess.
            double z = Math.Cos(Math.PI * (k - 0.25) / (n + 0.5)), dp;
            for (int it = 0; ; it++)
            {
                double p0 = 1, p1 = z;
                for (int m = 2; m <= n; m++) { double p2 = ((2 * m - 1) * z * p1 - (m - 1) * p0) / m; p0 = p1; p1 = p2; }
                double pn = n == 1 ? z : p1, pm = n == 1 ? 1 : p0;
                dp = n * (z * pn - pm) / (z * z - 1);
                double dz = pn / dp;
                z -= dz;
                if (Math.Abs(dz) < 1e-15 || it > 100) break;
            }
            double w = 2 / ((1 - z * z) * dp * dp);
            sum += w * f(mid + half * z);
        }
        return sum * half;
    }

    static async Task<float[]> Lms(Run run, float[] x, double[] s, int order)
    {
        // The sigmas as float32 values, the coefficients in double (as scipy's quad over a float32 array).
        var t = s.Select(v => (double)(float)v).ToArray();
        var ds = new List<float[]>();
        for (int i = 0; i < s.Length - 1; i++)
        {
            run.Check();
            var denoised = await run.Denoise(x, s[i]);
            var d = ToD(x, s[i], denoised);
            ds.Add(d);
            if (ds.Count > order) ds.RemoveAt(0);
            await run.Callback(denoised);
            if (s[i + 1] == 0)
            {
                x = denoised;
                run.Step(i);
                continue;
            }
            int cur = Math.Min(i + 1, order);
            var sum = new float[x.Length];
            for (int j = 0; j < cur; j++)
            {
                float c = (float)LinearMultistepCoeff(cur, t, i, j);
                var dj = ds[ds.Count - 1 - j];
                for (int k = 0; k < sum.Length; k++) sum[k] += c * dj[k];
            }
            for (int k = 0; k < x.Length; k++) x[k] += sum[k];
            run.Step(i);
        }
        return x;
    }

    static async Task<float[]> Dpmpp2SAncestral(Run run, float[] x, double[] s, bool cfgPP)
    {
        double eta = run.Eta();
        for (int i = 0; i < s.Length - 1; i++)
        {
            run.Check();
            var denoised = await run.Denoise(x, s[i]);
            await run.Callback(denoised);
            // On a flow model the plain form takes the flow step; the CFG++ form keeps the sigma-space (eps) step below, ComfyUI's as measured
            // (2026-11-29, Anima runs 14 / 15, cfg 4: every coefficient of both model calls and the noise, at sigma 1 and 0.9).
            if (run.Sampling.IsConst && !cfgPP)
            {
                x = await FlowDpmpp2SAncestralStep(run, x, denoised, s[i], s[i + 1], eta);
                run.Step(i);
                continue;
            }
            var (down, up) = AncestralStep(s[i], s[i + 1], eta);
            var u = cfgPP ? run.Uncond(denoised) : denoised;
            if (down == 0)
            {
                var d = ToD(x, s[i], u);
                x = cfgPP ? Step(denoised, d, down) : Step(x, d, down - (float)s[i]);
            }
            else
            {
                float t = -Log(s[i]), tNext = -Log(down), h = tNext - t, sMid = t + 0.5f * h;
                float sigT = MathF.Exp(-t), sigS = MathF.Exp(-sMid), sigNext = MathF.Exp(-tNext);
                if (cfgPP)
                {
                    // CFG++: both updates start from x + (D - U); the final one pairs the first guided estimate with the latest unconditional
                    // one (measured).
                    var shifted = new float[x.Length];
                    for (int k = 0; k < x.Length; k++) shifted[k] = x[k] + (denoised[k] - u[k]);
                    var x2 = LinCombine(shifted, sigS / sigT, denoised, -ExpM1(-h * 0.5f));
                    var denoised2 = await run.Denoise(x2, sigS);
                    var u2 = run.Uncond(denoised2);
                    for (int k = 0; k < x.Length; k++) shifted[k] = x[k] + (denoised[k] - u2[k]);
                    x = LinCombine(shifted, sigNext / sigT, denoised2, -ExpM1(-h));
                }
                else
                {
                    var x2 = LinCombine(x, sigS / sigT, denoised, -ExpM1(-h * 0.5f));
                    var denoised2 = await run.Denoise(x2, sigS);
                    x = LinCombine(x, sigNext / sigT, denoised2, -ExpM1(-h));
                }
            }
            if (s[i + 1] > 0) AddNoise(x, run.Noise.Next(), run.SNoise * up);
            run.Step(i);
        }
        return x;
    }

    /// <summary>e^v - 1 without cancellation, rounded to float.</summary>
    internal static float ExpM1(float v) => (float)(Math.Abs(v) < 1e-5 ? v + v * (double)v / 2 + v * (double)v * v / 6 : Math.Exp(v) - 1);

    static async Task<float[]> DpmppSde(Run run, float[] x, double[] s)
    {
        double eta = run.Eta(), r = run.Options.R ?? 0.5;
        var brownian = BrownianNoise.For(run, s);
        for (int i = 0; i < s.Length - 1; i++)
        {
            run.Check();
            var denoised = await run.Denoise(x, s[i]);
            await run.Callback(denoised);
            if (s[i + 1] == 0)
            {
                x = Step(x, ToD(x, s[i], denoised), (float)s[i + 1] - (float)s[i]);
                run.Step(i);
                continue;
            }
            if (run.Sampling.IsConst)
            {
                x = await FlowDpmppSdeStep(run, x, denoised, s[i], s[i + 1], eta, r, brownian);
                run.Step(i);
                continue;
            }
            float t = -Log(s[i]), tNext = -Log(s[i + 1]), h = tNext - t, sMid = t + h * (float)r;
            float fac = (float)(1 / (2 * r));
            float sigT = MathF.Exp(-t), sigS = MathF.Exp(-sMid), sigNext = MathF.Exp(-tNext);
            // Step 1: to the intermediate point, with its share of the noise.
            var (sd, su) = AncestralStep(sigT, sigS, eta);
            float s_ = -Log(sd);
            var x2 = LinCombine(x, MathF.Exp(-s_) / sigT, denoised, -ExpM1(t - s_));
            // The tree is queried at the schedule's own sigmas (and the midpoint): measured with ComfyUI (Fixtures/sampling, the queries logged),
            // its first query of a step is sigmas[i] as given, not exp(-t) of it, which can be an ulp off and round to another 1e-6 point.
            AddNoise(x2, brownian.Increment(s[i], sigS), run.SNoise * su);
            var denoised2 = await run.Denoise(x2, sigS);
            // Step 2: the whole step from a blend of the two estimates.
            (sd, su) = AncestralStep(sigT, sigNext, eta);
            float tNext_ = -Log(sd);
            var dd = LinCombine(denoised, 1 - fac, denoised2, fac);
            x = LinCombine(x, MathF.Exp(-tNext_) / sigT, dd, -ExpM1(t - tNext_));
            AddNoise(x, brownian.Increment(s[i], s[i + 1]), run.SNoise * su);
            run.Step(i);
        }
        return x;
    }

    static async Task<float[]> Dpmpp2M(Run run, float[] x, double[] s, bool cfgPP)
    {
        float[]? old = null;
        for (int i = 0; i < s.Length - 1; i++)
        {
            run.Check();
            var denoised = await run.Denoise(x, s[i]);
            await run.Callback(denoised);
            float t = -Log(s[i]), tNext = -Log(s[i + 1]), h = tNext - t;
            float ratio = MathF.Exp(-tNext) / MathF.Exp(-t), k = -ExpM1(-h);
            if (cfgPP)
            {
                x = await Dpmpp2MCfgPPStep(run, x, denoised, old, s, i);
                old = run.Uncond(denoised);
                run.Step(i);
                continue;
            }
            if (old is null || s[i + 1] == 0) x = LinCombine(x, ratio, denoised, k);
            else
            {
                float hLast = t - -Log(s[i - 1]), r = hLast / h;
                var dd = LinCombine(denoised, 1 + 1 / (2 * r), old, -(1 / (2 * r)));
                x = LinCombine(x, ratio, dd, k);
            }
            old = denoised;
            run.Step(i);
        }
        return x;
    }

    static async Task<float[]> Dpmpp2MSde(Run run, float[] x, double[] s, string solverType)
    {
        if (solverType is not ("heun" or "midpoint")) throw new ArgumentException("solver_type must be 'heun' or 'midpoint'.");
        double eta = run.Eta();
        float[]? old = null;
        float hLast = 0;
        BrownianNoise? brownian = null;
        for (int i = 0; i < s.Length - 1; i++)
        {
            run.Check();
            var denoised = await run.Denoise(x, s[i]);
            await run.Callback(denoised);
            if (s[i + 1] == 0) x = denoised;
            else if (run.Sampling.IsConst)
            {
                (x, hLast) = await FlowDpmpp2MSdeStep(run, x, denoised, old, hLast, s[i], s[i + 1], eta, solverType, brownian ??= BrownianNoise.For(run, s));
            }
            else
            {
                float t = -Log(s[i]), sNext = -Log(s[i + 1]), h = sNext - t, etaH = (float)eta * h;
                x = LinCombine(x, (float)s[i + 1] / (float)s[i] * MathF.Exp(-etaH), denoised, -ExpM1(-h - etaH));
                if (old is not null)
                {
                    float r = hLast / h, phi = -ExpM1(-h - etaH);
                    float c = solverType == "heun" ? (phi / (-h - etaH) + 1) * (1 / r) : 0.5f * phi * (1 / r);
                    var diff = Subtract(denoised, old);
                    for (int k = 0; k < x.Length; k++) x[k] += c * diff[k];
                }
                if (eta != 0) AddNoise(x, (brownian ??= BrownianNoise.For(run, s)).Increment(s[i], s[i + 1]), (float)s[i + 1] * MathF.Sqrt(-ExpM1(-2 * etaH)) * (float)run.SNoise);
                hLast = h;
            }
            old = denoised;
            run.Step(i);
        }
        return x;
    }

    static async Task<float[]> Dpmpp3MSde(Run run, float[] x, double[] s)
    {
        double eta = run.Eta();
        BrownianNoise? brownian = null;
        float[]? d1Prev = null, d2Prev = null;
        float? h1 = null, h2 = null;
        for (int i = 0; i < s.Length - 1; i++)
        {
            run.Check();
            var denoised = await run.Denoise(x, s[i]);
            await run.Callback(denoised);
            if (s[i + 1] == 0) x = denoised;
            else
            {
                bool flow = run.Sampling.IsConst;
                float t = flow ? (float)LamOf(run, s[i]) : -Log(s[i]), sNext = flow ? (float)LamOf(run, s[i + 1]) : -Log(s[i + 1]), h = sNext - t, hEta = h * ((float)eta + 1);
                float a = flow ? (float)AlphaOf(run, s[i + 1]) : 1f;
                float keepX = flow ? (float)(s[i + 1] / s[i] * Math.Exp(-eta * h)) : MathF.Exp(-hEta);
                x = LinCombine(x, keepX, denoised, -ExpM1(-hEta) * a);
                if (h2 is not null)
                {
                    float r0 = h1!.Value / h, r1 = h2.Value / h;
                    var d10 = Scale(Subtract(denoised, d1Prev!), 1 / r0);
                    var d11 = Scale(Subtract(d1Prev!, d2Prev!), 1 / r1);
                    float phi2 = ExpM1(-hEta) / hEta + 1, phi3 = phi2 / hEta - 0.5f;
                    for (int k = 0; k < x.Length; k++)
                    {
                        float d1 = d10[k] + (d10[k] - d11[k]) * r0 / (r0 + r1);
                        float d2 = (d10[k] - d11[k]) / (r0 + r1);
                        x[k] = x[k] + a * (phi2 * d1 - phi3 * d2);
                    }
                }
                else if (h1 is not null)
                {
                    float r = h1.Value / h, phi2 = ExpM1(-hEta) / hEta + 1;
                    var dd = Subtract(denoised, d1Prev!);
                    for (int k = 0; k < x.Length; k++) x[k] += a * phi2 * (dd[k] / r);
                }
                if (eta != 0) AddNoise(x, (brownian ??= BrownianNoise.For(run, s)).Increment(s[i], s[i + 1]), (float)s[i + 1] * MathF.Sqrt(-ExpM1(-2 * h * (float)eta)) * (float)run.SNoise);
                (h1, h2) = (h, h1);
            }
            (d1Prev, d2Prev) = (denoised, d1Prev);
            run.Step(i);
        }
        return x;
    }

    static float[] Scale(float[] a, float k)
    {
        var r = new float[a.Length];
        for (int i = 0; i < r.Length; i++) r[i] = a[i] * k;
        return r;
    }
}

using System.Numerics;
using System.Text.Json;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// The torchsde BrownianTree port (and NumPy's SeedSequence under it) against the libraries themselves: Fixtures/brownian/torchsde_reference.json
/// was written by numpy 2.4.6, torch 2.15.0 (CPU) and torchsde 0.2.6 (the versions ComfyUI's dpmpp_sde samplers run on here).
/// </summary>
public class BrownianTreeTests
{
    static JsonElement Reference()
    {
        var path = Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "brownian", "torchsde_reference.json");
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    [Test]
    public void SeedSequence_generates_NumPys_state()
    {
        foreach (var c in Reference().GetProperty("seedseq").EnumerateArray())
        {
            var key = c.GetProperty("spawn_key").EnumerateArray().Select(e => BigInteger.Parse(e.GetRawText())).ToList();
            var ss = new SeedSequence(BigInteger.Parse(c.GetProperty("entropy").GetRawText()), key, c.GetProperty("pool_size").GetInt32());
            var want = c.GetProperty("state").EnumerateArray().Select(e => e.GetUInt32()).ToArray();
            Assert.That(ss.GenerateState(4), Is.EqualTo(want), $"entropy {c.GetProperty("entropy")} key [{string.Join(",", key)}]");
        }
    }

    [Test]
    public void Torchs_seeded_randn_is_matched_for_uint32_seeds()
    {
        foreach (var c in Reference().GetProperty("randn").EnumerateArray())
        {
            var want = c.GetProperty("v").EnumerateArray().Select(e => e.GetSingle()).ToArray();
            var got = TorchRandom.Randn(c.GetProperty("seed").GetInt64(), c.GetProperty("n").GetInt32());
            // torch's vectorized normal_fill (16 at a time) takes log and cos from SLEEF: an ulp or so from .NET's MathF.
            float worst = Enumerable.Range(0, want.Length).Max(i => Math.Abs(got[i] - want[i]) / Math.Max(1f, Math.Abs(want[i])));
            TestContext.Out.WriteLine($"randn seed {c.GetProperty("seed")} n {want.Length}: largest relative difference {worst:E1}");
            Assert.That(worst, Is.LessThan(1e-6f));
        }
    }

    [Test]
    public void The_trees_increments_are_torchsdes()
    {
        var report = new List<string>();
        foreach (var c in Reference().GetProperty("tree").EnumerateArray())
        {
            int size = c.GetProperty("shape").EnumerateArray().Aggregate(1, (a, e) => a * e.GetInt32());
            var tree = new BrownianTree(c.GetProperty("t0").GetDouble(), c.GetProperty("t1").GetDouble(), c.GetProperty("seed").GetInt64(), size);
            foreach (var q in c.GetProperty("queries").EnumerateArray())
            {
                var want = q.GetProperty("w").EnumerateArray().Select(e => e.GetSingle()).ToArray();
                var got = tree.Increment(q.GetProperty("ta").GetDouble(), q.GetProperty("tb").GetDouble());
                double num = 0, den = 0;
                for (int i = 0; i < size; i++) { num += (got[i] - want[i]) * (double)(got[i] - want[i]); den += want[i] * (double)want[i]; }
                double rel = Math.Sqrt(num / den);
                report.Add($"seed {c.GetProperty("seed")} [{q.GetProperty("ta")}, {q.GetProperty("tb")}]: relative RMS {rel:E1}");
                // The ulps of torch's randn (above) carried through the tree's sums; a wrong split or seed is O(1).
                Assert.That(rel, Is.LessThan(1e-5), report[^1]);
            }
        }
        TestContext.Out.WriteLine(string.Join("\n", report));
    }
}

using SpawnGen.Studio.Run;

namespace SpawnGen.Server.Tests;

/// <summary>What the Studio's status bar says while devices of a hive share a run (TJ 2026-12-07: the device a node runs on, "and progress if possible").</summary>
public class RunVisualsTests
{
    static string Title(int id) => id switch { 7 => "KSampler", 1 => "Load Diffusion Model", _ => "VAE Decode" };

    [Test]
    public void The_status_names_the_device_and_its_steps()
    {
        var v = new RunVisuals();
        Assert.That(v.Work(null, "", Title), Is.Null);
        v.ExecutingNode = 7;
        Assert.That(v.Work("KSampler", " 3/8", Title), Is.EqualTo("KSampler 3/8"), "outside a hive nothing changes");
        v.Placement[7] = ("desktop", false, null); v.Placement[8] = ("this device", true, null);
        Assert.That(v.Work("KSampler", ": waiting", Title), Is.EqualTo("KSampler on desktop: waiting"));
        v.RemoteStatus = (1, null);
        Assert.That(v.Work("KSampler", "", Title), Is.EqualTo("KSampler on desktop: Load Diffusion Model"), "what it does before the first step");
        v.RemoteStatus = (7, "waiting on the other device");
        Assert.That(v.Work("KSampler", "", Title), Is.EqualTo("KSampler on desktop: waiting on the other device"));
        v.NodeProgress[7] = (7, 20);
        Assert.That((v.Work("KSampler", "", Title), v.RemoteFraction), Is.EqualTo(("KSampler on desktop 7/20", (double?)0.35)));
        v.ExecutingNode = 8;
        Assert.That(v.Work("VAE Decode", ": Downloading a file", Title), Is.EqualTo("VAE Decode: Downloading a file; KSampler on desktop 7/20"), "both at once");
        v.NodeProgress[7] = (20, 20);
        Assert.That((v.Work("VAE Decode", "", Title), v.RemoteFraction), Is.EqualTo(("VAE Decode", (double?)null)), "done there");
        v.ExecutingNode = null; v.NodeProgress[7] = (1, 4);
        Assert.That(v.Work(null, "", Title), Is.EqualTo("KSampler on desktop 1/4"));
        v.EndRun();
        Assert.That((v.Work(null, "", Title), v.RemoteFraction), Is.EqualTo(((string?)null, (double?)null)));
    }
}

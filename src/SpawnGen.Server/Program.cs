using SpawnGen.Server;

// SpawnGen server: the ComfyUI-shaped API plus the Studio, one process. Configure with appsettings or SpawnGen__ModelsPath etc.
// The hive owner's tool: `SpawnGen.Server hive enroll --owner <dir> --tracker <ws url> --out <dir> <label>=<device.pub hex> ...`
if (args.Length > 0 && args[0] == "hive") { Environment.ExitCode = await HiveCli.RunAsync(args[1..]); return; }
await ServerApp.Build(args).RunAsync();

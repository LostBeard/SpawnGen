using SpawnGen.Server;

// SpawnGen server: the ComfyUI-shaped API plus the Studio, one process. Configure with appsettings or SpawnGen__ModelsPath etc.
// The hive tools: `SpawnGen.Server hive init | pair | join | enroll ...` (run with no further arguments for the usage)
if (args.Length > 0 && args[0] == "hive") { Environment.ExitCode = await HiveCli.RunAsync(args[1..]); return; }
await ServerApp.Build(args).RunAsync();

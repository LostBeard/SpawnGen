using SpawnDev.RTC.Server.Extensions;

// The hive drives' local tracker: /announce, nothing else. ASPNETCORE_URLS chooses the port (the drives pass http://127.0.0.1:5591).
var app = WebApplication.CreateBuilder(args).Build();
app.UseWebSockets();
app.UseRtcSignaling("/announce");
app.Run();

# Samples the GPU adapter's dedicated and shared memory (all processes) every 0.5 s, with UTC time to match the drives' logs: time, dedicatedMB, sharedMB.
# Usage: powershell -File tools/gpu-memory-sampler.ps1 -Out mem.csv -Seconds 300   (run it beside a drive; read the whole timeline, not one point per node)
# the drives' logs: time, dedicated MB, shared MB. Stops after $Seconds.
param([string]$Out, [int]$Seconds = 600)
"time,dedicatedMB,sharedMB" | Out-File -Encoding utf8 $Out
$end = (Get-Date).AddSeconds($Seconds)
while ((Get-Date) -lt $end) {
  try {
    $s = (Get-Counter -Counter "\GPU Adapter Memory(*)\Dedicated Usage","\GPU Adapter Memory(*)\Shared Usage" -ErrorAction Stop).CounterSamples
    $ded = ($s | Where-Object { $_.Path -match 'dedicated usage' } | Measure-Object CookedValue -Maximum).Maximum / 1MB
    $sh = ($s | Where-Object { $_.Path -match 'shared usage' } | Measure-Object CookedValue -Maximum).Maximum / 1MB
    "{0},{1:F0},{2:F0}" -f (Get-Date).ToUniversalTime().ToString('HH:mm:ss.fff'), $ded, $sh | Out-File -Append -Encoding utf8 $Out
  } catch {}
  Start-Sleep -Milliseconds 500
}

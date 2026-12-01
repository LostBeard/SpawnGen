using System.Text;
using SpawnDev.ILGPU.QR;

namespace SpawnGen.Hive;

/// <summary>
/// A pairing invite as a QR code (SpawnDev.ILGPU.QR), for the new device to scan instead of pasting the text. The code holds the invite's RAW
/// BYTES (SpawnDev.ILGPU 5.4.63: EncodeMatrix(byte[]) / DecodeBytesAsync), half the size of its hex text, so a smaller code a phone camera
/// reads more easily. It is drawn as SVG from the module matrix: no pixels are made or copied.
/// </summary>
public static class HiveInvites
{
    /// <summary>The QR module matrix of the invite's bytes (true = dark), error correction M.</summary>
    public static bool[,] Matrix(byte[] invite) => QRCode.EncodeMatrix(invite, QRTables.ECLevel.M);

    /// <summary>The invite's bytes from the hex text the panel shows (and the Join box takes).</summary>
    public static byte[] FromHex(string inviteHex) => Convert.FromHexString(inviteHex.Trim());

    /// <summary>True when <paramref name="bytes"/> are a pairing invite (a scanned code that is something else is ignored).</summary>
    public static bool IsInvite(byte[] bytes)
    {
        try { SpawnDev.Swarm.Pairing.PairingInvite.FromBytes(bytes); return true; }
        catch (Exception) { return false; }
    }

    /// <summary>
    /// An SVG of the invite's QR code: one path of 1 x 1 squares, a 4-module quiet zone, black on white (scanners need the contrast whatever
    /// the page's theme), sized by the page's CSS.
    /// </summary>
    public static string QrSvg(byte[] invite)
    {
        var m = Matrix(invite);
        int n = m.GetLength(0), quiet = 4, size = n + 2 * quiet;
        var path = new StringBuilder();
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
                if (m[y, x]) path.Append('M').Append(x + quiet).Append(' ').Append(y + quiet).Append("h1v1h-1z");
        return $"<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {size} {size}\" shape-rendering=\"crispEdges\" role=\"img\" aria-label=\"pairing invite QR code\">" +
               $"<rect width=\"{size}\" height=\"{size}\" fill=\"#fff\"/><path fill=\"#000\" d=\"{path}\"/></svg>";
    }

    /// <summary>The QR code as text for a terminal: two module rows per line with half blocks, light on dark terminals reading as a normal code.</summary>
    public static string QrText(byte[] invite)
    {
        var m = Matrix(invite);
        int n = m.GetLength(0), quiet = 2;
        bool Dark(int x, int y) => x >= 0 && y >= 0 && x < n && y < n && m[y, x];
        var sb = new StringBuilder();
        for (int y = -quiet; y < n + quiet; y += 2)
        {
            for (int x = -quiet; x < n + quiet; x++)
            {
                bool top = Dark(x, y), bottom = Dark(x, y + 1);
                // light modules are drawn (the terminal background is the dark ink)
                sb.Append((!top, !bottom) switch { (true, true) => '█', (true, false) => '▀', (false, true) => '▄', _ => ' ' });
            }
            sb.Append('\n');
        }
        return sb.ToString();
    }

    /// <summary>
    /// The QR code as one YUV4MPEG2 frame (grayscale, <paramref name="moduleSize"/> pixels per module, a 4-module quiet zone): Chrome's fake camera
    /// (--use-file-for-fake-video-capture) shows it, so the Scan test runs without a real camera.
    /// </summary>
    public static byte[] QrY4m(byte[] invite, int moduleSize = 8)
    {
        var m = Matrix(invite);
        int n = m.GetLength(0), quiet = 4, side = (n + 2 * quiet) * moduleSize;
        if (side % 2 == 1) side++;
        var y = new byte[side * side];
        for (int py = 0; py < side; py++)
            for (int px = 0; px < side; px++)
            {
                int mx = px / moduleSize - quiet, my = py / moduleSize - quiet;
                bool dark = mx >= 0 && my >= 0 && mx < n && my < n && m[my, mx];
                y[py * side + px] = dark ? (byte)16 : (byte)235;
            }
        var chroma = new byte[side / 2 * (side / 2)];
        Array.Fill(chroma, (byte)128);
        using var ms = new MemoryStream();
        ms.Write(Encoding.ASCII.GetBytes($"YUV4MPEG2 W{side} H{side} F10:1 Ip A1:1 C420jpeg\n"));
        ms.Write(Encoding.ASCII.GetBytes("FRAME\n"));
        ms.Write(y);
        ms.Write(chroma);
        ms.Write(chroma);
        return ms.ToArray();
    }
}

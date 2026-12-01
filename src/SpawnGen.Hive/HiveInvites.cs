using System.Text;
using SpawnDev.ILGPU.QR;

namespace SpawnGen.Hive;

/// <summary>
/// A pairing invite as a QR code (SpawnDev.ILGPU.QR, TJ 2026-12-01), for the new device to scan instead of pasting the text. The code holds the
/// invite's hex text, exactly what the panel shows and the Join box takes, so scanning and pasting give the same thing. It is drawn as SVG
/// from the module matrix: no pixels are made or copied (scanning in the browser needs SpawnDev.ILGPU.QR overloads for JS image types).
/// </summary>
public static class HiveInvites
{
    /// <summary>The QR module matrix of <paramref name="inviteHex"/> (true = dark), error correction M.</summary>
    public static bool[,] Matrix(string inviteHex) => QRCode.EncodeMatrix(inviteHex, QRTables.ECLevel.M);

    /// <summary>
    /// An SVG of the invite's QR code: one path of 1 x 1 squares, a 4-module quiet zone, black on white (scanners need the contrast whatever
    /// the page's theme), sized by the page's CSS.
    /// </summary>
    public static string QrSvg(string inviteHex)
    {
        var m = Matrix(inviteHex);
        int n = m.GetLength(0), quiet = 4, size = n + 2 * quiet;
        var path = new StringBuilder();
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
                if (m[y, x]) path.Append('M').Append(x + quiet).Append(' ').Append(y + quiet).Append("h1v1h-1z");
        return $"<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {size} {size}\" shape-rendering=\"crispEdges\" role=\"img\" aria-label=\"pairing invite QR code\">" +
               $"<rect width=\"{size}\" height=\"{size}\" fill=\"#fff\"/><path fill=\"#000\" d=\"{path}\"/></svg>";
    }
}

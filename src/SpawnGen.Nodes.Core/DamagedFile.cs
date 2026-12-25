namespace SpawnGen.Nodes.Core;

/// <summary>
/// A reader meets a damaged file at any place: a table that ends early, a number that points behind the end. The checks of the runtime stop it there, with an error that says nothing to the person whose file it is. This turns it into one that does,
/// with the runtime's own inside. Sizes a file only claims are checked before memory is taken (<see cref="ClaimedSize"/>); this is not for them.
/// </summary>
internal static class DamagedFile
{
    static bool IsDamage(Exception e) => e is IndexOutOfRangeException or ArgumentException or EndOfStreamException or OverflowException or DivideByZeroException or KeyNotFoundException or NullReferenceException;

    static InvalidDataException Said(string kind, Exception e) => new($"This {kind} is damaged: it ends early, or its parts do not fit together.", e);

    public static T Read<T>(string kind, Func<T> read) { try { return read(); } catch (Exception e) when (IsDamage(e)) { throw Said(kind, e); } }

    public static async Task<T> ReadAsync<T>(string kind, Func<Task<T>> read) { try { return await read().ConfigureAwait(false); } catch (Exception e) when (IsDamage(e)) { throw Said(kind, e); } }
}

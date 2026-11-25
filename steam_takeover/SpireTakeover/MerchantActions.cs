using System;
using System.Threading.Tasks;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace SpireTakeover;

internal static class MerchantActions
{
    // v0.113 moved both the local inventory and the purchase command onto the synchronizer.
    private static readonly System.Reflection.PropertyInfo? Sync =
        AccessTools.Property(typeof(RunManager), "MerchantSynchronizer");

    internal static MerchantInventory Inventory(MerchantRoom room)
    {
        var owner = Sync?.GetValue(RunManager.Instance) ?? (object)room;
        return (MerchantInventory)AccessTools.Method(owner.GetType(), "GetLocalInventory").Invoke(owner, null)!;
    }

    internal static Task Purchase(MerchantRoom room, MerchantEntry entry)
    {
        if (Sync?.GetValue(RunManager.Instance) is { } sync)
            return (Task)AccessTools.Method(sync.GetType(), "PurchaseLocalEntry").Invoke(sync, new object[] { entry })!;
        return (Task)AccessTools.Method(typeof(MerchantEntry), "OnTryPurchaseWrapper")
            .Invoke(entry, new object[] { Inventory(room), false })!;
    }
}

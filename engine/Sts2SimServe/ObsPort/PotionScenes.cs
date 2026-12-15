using System.Text.Json;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Factories;
using Sts2Sim.Core.Map;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Models.Relics;
using Sts2Sim.Core.Rewards;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

namespace Sts2SimServe;

// Controlled combat fixtures. Map history sets the floor and encounter cursor only.
// No claim that the deck was acquired along this path.
public sealed partial class ObsAdapter
{
    static (RunState Run, Player Player, RoomType Room) Fixture(JsonElement req)
    {
        int act = req.GetProperty("act").GetInt32();
        var room = req.GetProperty("room").GetString() switch {
            "monster" => RoomType.Monster, "elite" => RoomType.Elite, "boss" => RoomType.Boss,
            _ => throw new ArgumentException("Invalid room")
        };
        if (act is < 1 or > 3) throw new ArgumentException("Invalid act");
        var run = new RunState(req.GetProperty("seed").GetString()!, 10);
        var player = Player.CreateForNewRun(ModelDb.Character<Defect>(), run);
        run.AddPlayer(player);
        for (int i = 1; i < act; ++i)
        {
            VisitParents(run, run.Map.BossMapPoint);
            run.AddVisitedMapCoord(run.Map.BossMapPoint.coord);
            run.AdvanceToNextAct();
        }
        player.Odds.PotionReward.OverrideCurrentValue(req.GetProperty("odds").GetSingle());
        return (run, player, room);
    }

    static void VisitParents(RunState run, MapPoint p)
    {
        if (p == run.Map.StartingMapPoint) return;
        var parent = p.parents.OrderBy(a => a.coord.col).First();
        VisitParents(run, parent);
        run.AddVisitedMapCoord(parent.coord);
        switch (parent.PointType)
        {
            case MapPointType.Monster: run.PullNextEncounter(RoomType.Monster); break;
            case MapPointType.Elite: run.PullNextEncounter(RoomType.Elite); break;
            case MapPointType.Boss: run.PullNextEncounter(RoomType.Boss); break;
        }
    }

    static void SetPotionSlots(Player player, JsonElement req)
    {
        bool belt = req.TryGetProperty("belt", out var b) && b.GetBoolean();
        if (belt) RelicCmd.Obtain(ModelDb.Relic<PotionBelt>(), player).GetAwaiter().GetResult();
        if (req.TryGetProperty("capacity", out var size))
        {
            int capacity = size.GetInt32();
            // A10 starts with two slots. The three slot relics grant +1, +2 and +4.
            if (capacity is < 1 or > 9) throw new ArgumentException("Invalid potion capacity");
            int delta = capacity - player.MaxPotionCount;
            if (belt && delta != 0) throw new ArgumentException("Capacity does not match Potion Belt");
            if (delta > 0) player.GrowPotionSlots(delta);
            if (delta < 0) player.SubtractFromMaxPotionCount(-delta);
        }

        var potions = req.GetProperty("potions");
        if (potions.GetArrayLength() > player.MaxPotionCount)
            throw new ArgumentException("Potion list exceeds capacity");
        // AddPotionInternal clones each canonical bottle into the first free slot.
        // Reserve gaps until all later bottles have been placed, before starting combat.
        var gaps = new List<PotionModel>();
        foreach (var p in potions.EnumerateArray())
        {
            string id = p.GetString() ?? "BLOCK_POTION";
            var owned = player.AddPotionInternal(ModelDb.GetById<PotionModel>(new ModelId("POTION", id)));
            if (p.ValueKind == JsonValueKind.Null) gaps.Add(owned);
        }
        foreach (var gap in gaps) player.RemovePotionInternal(gap);
    }

    internal Session StartPotionScene(JsonElement req)
    {
        var (run, player, room) = Fixture(req);
        int hp = req.GetProperty("hp").GetInt32();
        if (hp < 1 || hp > player.Creature.MaxHp) throw new ArgumentException("Invalid HP");
        player.Creature.SetCurrentHpInternal(hp);
        SetPotionSlots(player, req);
        foreach (var item in req.GetProperty("remove").EnumerateArray())
            player.Deck.RemoveInternal(player.Deck.Cards.First(c => c.Id.Entry == item.GetString()));
        foreach (var item in req.GetProperty("add").EnumerateArray())
        {
            string id = item.GetString()!;
            var c = (CardModel)ModelDb.GetById<CardModel>(new ModelId("CARD", id.TrimEnd('+'))).MutableClone();
            c.FloorAddedToDeck = 1;
            c.AssignOwner(player);
            if (id.EndsWith('+')) c.Upgrade();
            player.Deck.AddInternal(c);
        }
        bool second = req.GetProperty("second").GetBoolean();
        if (second && (run.Map.SecondBossMapPoint == null || room != RoomType.Boss))
            throw new ArgumentException("No second boss here");
        MapPoint target;
        if (room == RoomType.Boss)
            target = second ? run.Map.SecondBossMapPoint! : run.Map.BossMapPoint;
        else
        {
            var type = room == RoomType.Monster ? MapPointType.Monster : MapPointType.Elite;
            var points = run.Map.GetAllMapPoints().Where(p => p.PointType == type)
                .OrderBy(p => p.coord.row).ThenBy(p => p.coord.col).ToArray();
            target = points[req.GetProperty("index").GetInt32() % points.Length];
        }
        VisitParents(run, target);
        var s = Session.Start(run, target, req.GetProperty("room").GetString()!);
        if (run.CurrentRoom?.RoomType != room) throw new InvalidOperationException("Unexpected room");
        _run.Root = new RootContext(run, 10);
        if (run.CurrentActSecondBossEncounter is { } other)
            _run.Root.Header[17] = Vocab.Id("ENCOUNTER." + other.IdEntry);
        _steps0 = 0;
        return s;
    }

    // Separate RNG from combat and search. Only called for outcome accounting.
    internal static byte[] SampleOffer(JsonElement req)
    {
        var (run, player, room) = Fixture(req);
        bool eligible = room != RoomType.Boss || run.CurrentActIndex != 2;
        var reward = eligible ? RewardsSet.GenerateFor(player, room, run).Potion?.Potion : null;
        var pool = req.TryGetProperty("pool", out var want) && want.GetBoolean()
            ? PotionFactory.GetOutOfCombatPool(player).Select(p => new { id = p.Id.Entry, rarity = p.Rarity.ToString() }).ToArray()
            : null;
        return JsonSerializer.SerializeToUtf8Bytes(new { eligible, offer = reward?.Id.Entry,
            odds = player.Odds.PotionReward.CurrentValue, pool });
    }
}

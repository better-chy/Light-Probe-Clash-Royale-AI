"""Read-only replay audit, append-only examination sets, renewable training pool."""
import argparse
import gzip
import json
import sqlite3
import zlib
from collections import Counter
from pathlib import Path

from runtime import HERE

PROBE = HERE.parent / 'Light_probev1'
DATA = HERE / 'data'
MODEL = 'Kylmaro-PlanC-u280.pt'
OUR = ['FirespiritHut', 'ElectroWizard', 'GiantSkeleton', 'Assassin', 'RageBarbarian', 'BattleRam', 'Heal', 'Arrows']
FORMS = {'FirespiritHut': 'evo', 'BattleRam': 'evo', 'ElectroWizard': 'hero'}
TOWER = 'King_PrincessTowers'
# Cards that trigger CRForge LadderEnv REFUSAL_NOT_MODELLED (verified via live play scan).
UNSUPPORTED_CARDS = frozenset({'Mirror'})


def names():
    with gzip.open(PROBE/'native_runner/data/competitive/card_specs.json.gz') as f:
        return {r['card_id']: r['name'] for r in json.load(f)['specs']}


def decode_parameter(value, slot, cost):
    # probe/NULLS_READER.md: the low nibble is the CURRENT form only.
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError('missing or invalid packed parameter')
    if ((value >> 22) & 63) != slot+1 or (value >> 28) != cost:
        raise ValueError('slot or cost mismatch')
    role, current = (value >> 19) & 3, value & 15
    if role == 3 or current not in (0, role) or (role == 2 and current != 2):
        raise ValueError('inconsistent slot flags')
    return (None, 'evo', 'hero')[role]


def deck_descriptor(raw, mapping):
    cards, forms = [], {}
    for i, entry in enumerate(sorted(json.loads(raw), key=lambda x: x['deckSlot'])):
        card = mapping[entry['cardId']]
        if i != entry['deckSlot'] or card in cards:
            raise ValueError('duplicate card or invalid slot')
        cards.append(card)
        form = decode_parameter(entry['cardParameter'], i, entry['cost'])
        if form:
            forms[card] = form
    if len(cards) != 8:
        raise ValueError('incomplete deck')
    return dict(cards=cards, forms=forms)


def key(d):
    return tuple(sorted(d['cards'])), tuple(sorted(d['forms'].items()))


def resolve(deck, mapping):
    # Accept legacy exports with raw global IDs as well as the frozen names.
    def name(c):
        return mapping[int(c[5:])] if c.startswith('card:') else c
    result = dict(cards=[name(c) for c in deck['cards']],
                  forms={name(c): f for c, f in deck['forms'].items()})
    if len(set(result['cards'])) != 8 or not set(result['forms']) <= set(result['cards']):
        raise ValueError('invalid frozen deck')
    return result


def losses(db, mapping):
    ok, reject = {}, {}
    db.row_factory = sqlite3.Row
    for r in db.execute("""SELECT * FROM matches WHERE recorded_by=? AND recorded_side in (0,1)
                         AND winner = 1-recorded_side ORDER BY id""", ('ai:'+MODEL,)):
        mid, side = r['id'], r['recorded_side']
        try:
            span = r['last_tick']-r['first_tick']
            if span < 600 or r['plays'] < 8 or r['frames'] < 250 or r['frames']/(1+span) < .20:
                raise ValueError('short or sparse')
            own, opp = [deck_descriptor(r['deck'+str(q)], mapping) for q in (side, 1-side)]
            if key(own) != key(dict(cards=OUR, forms=FORMS)):
                raise ValueError('different candidate deck')
            data = db.execute('SELECT data FROM frames WHERE match_id=?', (mid,)).fetchone()
            if not data:
                raise ValueError('missing frames')
            lines = zlib.decompress(data[0]).splitlines()
            if not lines:
                raise ValueError('empty frames')
            end = json.loads(lines[-1])
            if len(lines) != r['frames'] or not end['ended'] or end['winner'] != r['winner']:
                raise ValueError('incomplete finish')
            ticks = [json.loads(line)['tick'] for line in lines]
            if any(not 0 < b-a <= 200 for a,b in zip(ticks,ticks[1:])):
                raise ValueError('timestamp discontinuity over 10 seconds')
            ok[mid] = own, opp
        except (ValueError, KeyError, TypeError, zlib.error) as exc:
            reject[mid] = str(exc)
    return ok, reject


def dump(path, d, exclusive=False):
    with path.open('x' if exclusive else 'w', encoding='utf8', newline='\n') as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
        f.write('\n')


def freeze(path, pairs, version):
    if path.exists():
        return
    games = []
    for i, (mid, (own, opp)) in enumerate(pairs.items()):
        for side in (0, 1):
            games.append(dict(source_match=mid, model_side=side, seed=700000+i,
                              deck0=opp if side else own, deck1=own if side else opp))
    dump(path, dict(frozen=True, model=MODEL, version=version, games=games, loss_count=len(pairs)), True)


def exam_games(path, pairs=None):
    d = json.loads(path.read_text())
    lookup = names()
    games, fixtures = {}, {}
    if not d['frozen'] or d['model'] != MODEL:
        raise ValueError('unexpected frozen set')
    for row in d['games']:
        side, mid = row['model_side'], row['source_match']
        decks = tuple(resolve(row['deck'+str(q)], lookup) for q in (side,1-side))
        if side not in (0,1) or key(decks[0]) != key(dict(cards=OUR, forms=FORMS)):
            raise ValueError('candidate mismatch')
        if pairs is not None and pairs[mid] != decks:
            raise ValueError(f'frame mismatch {mid}')
        if (mid,side) in games:
            raise ValueError('duplicate exam pair')
        fixture = (row['seed'], decks)
        if fixtures.setdefault(mid, fixture) != fixture:
            raise ValueError('side swap changed seed or decks')
        games[mid,side] = dict(entry=mid, cand_seat=side, seed=row['seed'], opp=dict(**decks[1], tower=TOWER))
    if len(games) != 2*d['loss_count'] or any((mid,1-s) not in games for mid,s in games):
        raise ValueError('incomplete exam pairs')
    return list(games.values())


def cumulative_pairs(previous, pairs):
    """Keep earlier fixtures in their original order even if the DB was pruned."""
    exam_games(previous)
    rows = json.loads(previous.read_text())['games']
    combined = {}
    for row in rows:
        if row['model_side'] != 0:
            continue
        mid = row['source_match']
        if row['seed'] != 700000 + len(combined):
            raise ValueError(f'unexpected legacy seed for match {mid}')
        decks = (row['deck0'], row['deck1'])
        if mid in pairs and pairs[mid] != decks:
            raise ValueError(f'conflicting match ID {mid} between replay DB and frozen set')
        combined[mid] = decks
    combined.update(pairs)
    return combined


def pool(pairs, version=1):
    pain = {}
    for _, d in pairs.values():
        if UNSUPPORTED_CARDS.intersection(d['cards']):
            continue
        item = pain.setdefault(key(d), dict(**d, src='losses', tower=TOWER, weight=0))
        item['weight'] += 1
    base = {}
    own = dict(cards=OUR, forms=FORMS, tower=TOWER, weight=1, src='snapshot')
    for d in json.loads((DATA/'deck_pool_v2.json').read_text())['decks']:
        k = key(d)
        if UNSUPPORTED_CARDS.intersection(d['cards']):
            continue
        if k not in pain and k != key(own) and len(k[0]) == len(set(k[0])) == 8:
            base.setdefault(k, dict(d, src='base', weight=1))
    # Keep mirrors in the snapshot layer even if a future loss is a mirror.
    pain.pop(key(own), None)
    ranked = sorted(json.loads((DATA/'deck_pool_v2.json').read_text())['decks'],
                    key=lambda x: -x['weight'])
    strong = [own]
    for d in ranked:
        if len(strong) == 6:
            break
        if key(d) in base:
            strong.append(dict(base.pop(key(d)), src='snapshot'))
    mix = (dict(base=.75, losses=.15, snapshot=.10) if version >= 2
           else dict(base=.55, losses=.30, snapshot=.15))
    return dict(source_mix=mix,
                max_exact_deck_fraction=.04, decks=list(base.values())+list(pain.values())+strong)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', type=Path, default=PROBE/'recordings/replays.db')
    ap.add_argument('--version', type=int, required=True)
    ap.add_argument('--out-dir', type=Path, default=DATA)
    args = ap.parse_args()
    if args.version < 1:
        ap.error("version must be positive")
    dest = args.out_dir
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/f'exam_my_losses_v{args.version}.json'
    pool_path = dest/f'deck_pool_stage2_v{args.version}.json'
    report = dest/f'harvest_losses_report_v{args.version}.json'
    for target in (path, pool_path, report):
        if target.exists():
            ap.error(f'{target} already exists, choose a new version or output directory')
    db = sqlite3.connect(args.db.resolve().as_uri()+'?mode=ro', uri=True)
    try:
        pairs, reject = losses(db, names())
    finally:
        db.close()
    previous_count = 0
    if args.version > 1:
        previous = dest/f'exam_my_losses_v{args.version - 1}.json'
        if not previous.exists():
            previous = DATA/previous.name
        previous_count = json.loads(previous.read_text())['loss_count']
        pairs = cumulative_pairs(previous, pairs)
    if not pairs:
        raise ValueError('No valid games')
    mixed = pool(pairs, args.version)
    excluded = [mid for mid, (_, d) in pairs.items() if UNSUPPORTED_CARDS.intersection(d['cards'])]
    freeze(path, pairs, args.version)
    games = exam_games(path, pairs)
    out = dict(losses=list(pairs), added=list(pairs)[previous_count:], excluded_from_pool=excluded,
               rejected=reject, exam_games=len(games), source_mix=mixed['source_mix'],
               roles=Counter(v for _,d in pairs.values() for v in d['forms'].values()),
               decks=Counter(d['src'] for d in mixed['decks']))
    dump(pool_path, mixed, exclusive=True)
    dump(report, out, exclusive=True)
    print(out)


if __name__ == '__main__':
    main()

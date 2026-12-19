"""
Survivorship-safe universe as a function of D and entity_id  (design s3 / Component
2).

Universe membership becomes a function of the as-of date D over a UNION of currently
-traded names and the delisted registry, keyed on entity_id (entity_id.py).

  * as_of=None  -> today: exact current behaviour.  The caller keeps the existing
    getData_gen live path (available-traded/list ∩ statement-symbol-lists, page-0
    prune) -- build_universe(None) simply returns the live symbols as bare
    entity_ids, so nothing about a live run changes.
  * as_of=D     -> PIT membership over the union of entities via alive_as_of:
    RETAIN entities alive-at-D even if dead now; DROP entities not yet IPO'd or
    already dead at D.  This inverts the live prune (which correctly drops dead names
    -- you cannot buy a dead stock TODAY -- but is wrong for a historical D).

This module is the PREDICATE + union; it deliberately does not fetch or read the
live endpoints (that stays in getData_gen).  It is pure and offline-testable.
"""
import pandas as pd

import entity_id as eid


def _ts(x):
    """Coerce to Timestamp or None (NaT-safe)."""
    if x is None:
        return None
    t = pd.to_datetime(x, errors="coerce")
    return None if pd.isna(t) else t


def _live_records(live_symbols):
    """Normalise the live-occupant input to a list of dicts carrying at least
    'symbol' (and, when the caller passes a DataFrame, any 'entity_id'/'ipoDate'/
    'exchange' it knows).  A bare iterable of tickers becomes {'symbol': s}."""
    if isinstance(live_symbols, pd.DataFrame):
        return live_symbols.to_dict("records")
    return [{"symbol": s} for s in live_symbols]


def non_common_registry_symbols(registry):
    """{symbol: rule} for every delisted-registry line that is NOT a common share -- preferred
    series, notes, warrants, rights, units -- by THE LIVE UNIVERSE'S OWN RULE,
    `getData_gen.filter_non_common_instruments`, fed the registry's `companyName`.

    THE HOLE THIS CLOSES (2026-12-15).  The live universe passes that filter before a single
    statement is fetched, so the 12-15 panel holds ZERO `-P*` lines.  The DEAD side of a PIT
    universe never did: registry entities went straight into `build_universe`, and FMP's
    delisted list carries every redeemed preferred and matured note.  That is how CMRE-PE
    (Costamare's Series E preferred, redeemed 2024) reached the 2022 backtest top-20, beside
    DLNG-PB, L-PB.TO, BPOPN (a trust preferred) and OXSQZ (a baby bond) in other windows.
    Same rule as live, not a wider one: a backtest that admits instruments the live run
    refuses is grading a different universe.  Silent and CSV-free (`log_csv=False`): this
    runs once per anchor and must not overwrite the live run's ExcludedShareClasses file.

    THE REGISTRY'S `exchange` IS PASSED THROUGH (2026-12-16), because the live rule's fifth
    letter test (`getData_gen` rule D) needs it.  Without it GAINM (Gladstone Investment
    preferred), OXSQZ (an Oxford Square baby bond, name truncated to "... - 6") and FAGNX (a
    Fidelity mutual-fund class) all passed: their names carry no instrument word, and rule C
    never sees the four-letter common, which is live and so absent from the registry.  The
    docstring above listed OXSQZ as closed on 2026-12-15; it was not, until this change.
    """
    if registry is None or 'symbol' not in getattr(registry, 'columns', []) or not len(registry):
        return {}
    import getData_gen as _gdg      # lazy: this module stays importable without the fetcher
    df = pd.DataFrame({'symbol': registry['symbol'].astype(str).values,
                       'name': (registry['companyName'].fillna('').astype(str).values
                                if 'companyName' in registry.columns else '')})
    if 'exchange' in registry.columns:
        df['exchangeShortName'] = registry['exchange'].fillna('').astype(str).values
    df = df.drop_duplicates('symbol').reset_index(drop=True)
    reason = _gdg.non_common_reasons(df)
    return {s: r for s, r in zip(df['symbol'], reason) if r}


def build_universe(live_symbols, registry=None, as_of=None, exchange_filter=None):
    """Return the set of entity_ids in the universe as-of `as_of`.

    live_symbols : iterable of currently-traded symbols (bare tickers), OR a
        DataFrame with a 'symbol' column (optionally 'entity_id'/'ipoDate'/
        'exchange').
    registry : optional DataFrame of delisted-registry entities with columns
        entity_id, symbol, ipoDate, delistedDate, exchange (design Component 3).
    as_of : None (=today, live behaviour) or a date D.
    exchange_filter : optional set of allowed exchanges.

    Returns a sorted list of entity_ids.

    as_of=D forms the UNION of (1) the delisted-registry entities alive_as_of D and
    (2) the live occupants (survivors).  Forming this union INSIDE the function is
    load-bearing: iterating the registry alone would silently drop every survivor
    whenever the caller passes a delisted-only registry -- REVERSE survivorship, the
    dominant original-bias class (design s0) inverted.  Survivors are alive today by
    construction, so they are never dropped from a historical universe; a live name
    is excluded at D only when we can POSITIVELY establish it had not yet IPO'd by D.
    """
    if as_of is None:
        # live: bare symbols only, exactly as today.  The page-0 prune etc. remain
        # the caller's job -- this returns the live occupants untouched.
        return sorted({r["symbol"] for r in _live_records(live_symbols)})

    D = pd.Timestamp(as_of)
    members = set()

    # (1) delisted-registry entities alive at D: RETAIN delisted-later survivors,
    #     DROP names dead-before-D or not-yet-IPO'd at D (alive_as_of predicate).
    reg_by_eid = {}
    #  Non-common registry lines never enter (see `non_common_registry_symbols`).
    _non_common = non_common_registry_symbols(registry) if registry is not None else {}
    if registry is not None and "entity_id" in registry.columns:
        reg = registry.copy()
        for col in ("ipoDate", "delistedDate"):
            if col in reg.columns:
                reg[col] = pd.to_datetime(reg[col], errors="coerce")
        for _, row in reg.iterrows():
            ent = row.to_dict()
            reg_by_eid[ent["entity_id"]] = ent
            if exchange_filter is not None and ent.get("exchange") not in exchange_filter:
                continue
            if str(ent.get("symbol")) in _non_common:
                continue
            if eid.alive_as_of(ent, D):
                members.add(ent["entity_id"])

    # (2) UNION IN the live occupants (survivors).  The live occupant keeps the bare
    #     symbol as its entity_id (entity_id.py), so map symbol -> bare entity_id and
    #     borrow ipoDate/exchange from the registry row when the live input omits it.
    for rec in _live_records(live_symbols):
        sym = rec["symbol"]
        ent_id = rec.get("entity_id", sym)
        ref = reg_by_eid.get(ent_id, {})
        exch = rec.get("exchange", ref.get("exchange"))
        if exchange_filter is not None and exch is not None and exch not in exchange_filter:
            continue
        ipo = _ts(rec.get("ipoDate")) or _ts(ref.get("ipoDate"))
        if ipo is not None and ipo > D:
            # positively not-yet-public at D -> genuinely absent, not a survivor drop
            continue
        members.add(ent_id)

    return sorted(members)

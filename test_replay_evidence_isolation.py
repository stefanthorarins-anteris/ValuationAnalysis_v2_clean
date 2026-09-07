# -*- coding: utf-8 -*-
"""THE FILE NAMED FOR A RUN MUST DESCRIBE THAT RUN (register Q-93).

THE DEFECT, MEASURED ON THE SHIPPED 2026-09-01 RUN
--------------------------------------------------
The production carve-out deduped `2362 lines -> 2068 issuers (collapsed 294)`.  The
`DedupSurvivorReport_2026-09-01.csv` that shipped holds **666** collapses and is
BYTE-IDENTICAL to the 08-31 file -- md5 `37f3fb017bd82960ef5c8ac36f3fd90f`, 87,720 bytes,
both dates.  It documents a 4,959-line PIT dead-merged replay panel.

`partition_universe` names its evidence CSVs after TODAY'S DATE and nothing else, so every
caller writes the same path and the LAST one wins.  Counted in the run log
(`logs/run_20260901_095625.log`): ELEVEN writes to that one path, not five --

    line  259   production carve            2362 ->  2068  (collapsed 294)
    lines 2733..3339   the seven anchors of `depth x horizon avg-TR grid`
    lines 4040, 4137, 4237   the three anchors of `stage-1 gate attribution`

-- and the winner is line 4237, `4959 lines -> 4293 issuers (collapsed 666)`, which is the
666 rows in the shipped file.  `CurrencyFloorFlips_2026-09-01.csv` was written eleven times
for the same reason.  `DedupSurvivorReport` 08-27 == 08-28 and 08-29 == 08-31 == 09-01 by
md5, so this has been happening for weeks.

`DollarVolumeFloor` IS THE ONE THAT ESCAPED, and it shows the shape of the fix: it is
written only when a caller asks for the traded-value floor, `postBoWrapper` is the only
caller that ever asks, and it was written EXACTLY ONCE (log line 256).  Its protection is
an OPT-IN whose default is the safe direction.

THE FIX UNDER TEST.  `carveOut.partition_universe` takes `replay_label`; `None` means THE
PRODUCTION RUN and claims the production filenames, and ANYTHING ELSE -- INCLUDING THE
DEFAULT -- writes `output/replay/<kind>_<date>_replay_<label>.csv`.  The default is the
replay path on purpose: an offline caller added later cannot damage the production artifact
by forgetting a parameter.

MUTATION EVIDENCE -- WHICH OF THESE ACTUALLY FAILS ON THE UNFIXED FILE
---------------------------------------------------------------------
The pre-fix `carveOut.py` was copied aside byte-identically and loaded off a shadow
`sys.path`; no `git stash` and no `git checkout` touched this shared working tree.  FOUR
tests fail there on an ARTIFACT, which is the proof:

  * `..._OVERWRITE_the_runs_DEDUP_REPORT`      -- "a replay pass overwrote the run own
                                                  dedup report: 649 bytes -> 1149 bytes"
  * `..._ROW_COUNT_IS_the_runs_OWN_COLLAPSE_COUNT` -- the log line carried no count at all
  * `..._OVERWRITE_the_runs_CURRENCY_FLOOR_FLIPS`  -- no separate replay file exists
  * `test_the_DEFAULT_writes_the_REPLAY_path...`   -- "the DEFAULT wrote the production
                                                  filename"

The REST are structural (AST / manifest / label-sanitising / the write-guard rule) and fail
pre-fix with `AttributeError: no attribute evidence_csv_path` or `no attribute
REPLAY_EVIDENCE_SUBDIR`, i.e. they prove NOVELTY, not behaviour.  Said here rather than
left for a reviewer to notice.  They are kept because the thing they pin -- ONE
path-building function, ONE production claimant, ONE guarded directory -- has no run-time
signature: "asked once" and "asked twice and currently agreeing" look identical from
outside.  The write-guard test's behavioural half is not reproducible as a pre-fix
assertion at all (the directory it guards did not exist before), so it is recorded as a
MEASUREMENT instead, on the test itself.

NO NETWORK.  `partition_universe` is pure pandas over injected frames; the two map loaders
are replaced.  EVERY WRITE GOES TO `tmp_path`: `transfer_utils.EVIDENCE_DIR` is
monkeypatched AND the CWD is moved, because the two writers resolve against different bases
(see `carveOut.evidence_csv_path`) and the repo write guard is live for both.
"""
import ast
import io
import os
import sys

import numpy as np
import pandas as pd
import pytest

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import carveOut as co              # noqa: E402


#  Real-ish TFPM figures: an issuer's lines carry an IDENTICAL `marketCap`, which is the
#  K2 grouping rule (`test_live_dedup.test_K2_marketcap_groups_the_pair_with_no_names`).
#  So a pool of N duplicate PAIRS collapses N lines, deterministically and with no name map.
def _pool(n_pairs, n_singles=6, mcap_base=7.0e9):
    #  EVERY GROUPING KEY IS DISTINCT ACROSS GROUPS AND SHARED ONLY WITHIN A PAIR, AND THE
    #  FIRST TWO CUTS OF THIS FIXTURE GOT THAT WRONG IN TWO DIFFERENT WAYS -- recorded,
    #  because a fixture that collapses for the wrong reason makes every row-count assertion
    #  below true without testing Q-93 at all:
    #    * one share count for every pair -> the SHARES survivor term merged the whole pool
    #      (12 lines -> 1 issuer, collapsed 11);
    #    * one (revenue, netIncome, totalAssets) triple for every row -> K1 (statement
    #      identity) is EXACTLY that triple, so it merged the whole pool again
    #      (14 lines -> 1, collapsed 13, `decided by shares=12`).
    #  Each group now varies all of them; the pair is held by K2 (exact marketCap
    #  corroborated by `date`), which is the real cross-listing edge.
    rows, sources = [], []
    for i in range(n_pairs):
        keys = (mcap_base + i * 1.0e7, 2.0e8 + i * 1.0e6,
                5.0e8 + i * 3.0e6, 1.0e7 + i * 7.0e5, 1.0e9 + i * 1.1e7)
        for suffix in ('', '.TO'):
            s = 'P%02d%s' % (i, suffix)
            sources.append(s)
            rows.append((s,) + keys)
    for i in range(n_singles):
        s = 'S%02d' % i
        sources.append(s)
        rows.append((s, 1.0e9 + i * 1.0e8, 5.0e7 + i * 1.0e6,
                     2.0e8 + i * 5.0e6, 4.0e6 + i * 3.0e5, 6.0e8 + i * 9.0e6))
    cdx = pd.DataFrame([{'source': s, 'date': pd.Timestamp('2026-03-31'),
                         'marketCap': mc, 'reportedCurrency': 'USD',
                         'weightedAverageShsOut': sh,
                         'totalStockholdersEquity': 5.0e8, 'totalAssets': ta,
                         'revenue': rev, 'netIncome': ni}
                        for s, mc, sh, rev, ni, ta in rows])
    bo = pd.DataFrame({'source': sources,
                       'score': np.linspace(1.0, 0.0, len(sources))})
    tickers = pd.DataFrame({'symbol': sources, 'name': ['N-' + s for s in sources]})
    return sources, bo, cdx, tickers


def _carve(monkeypatch, tmp_path, n_pairs, label='__DEFAULT__'):
    """Drive the REAL `partition_universe` with every write aimed at `tmp_path`.

    `label='__DEFAULT__'` -> pass NOTHING, i.e. exercise the default a forgetful caller
    gets.  Otherwise `replay_label=<label>` (including `None`, the production run).

    IT PASSES THE KEYWORD ONLY IF THE TARGET HAS IT, which is what makes the mutation proof
    BEHAVIOURAL rather than a novelty check: handing the pre-fix `partition_universe` a
    keyword it does not have raises `TypeError` before anything is written, so every
    assertion would fail on the missing API and none on the clobbered file.  Omitting it
    drives the UNFIXED function exactly as it shipped -- both passes onto one path -- and
    the assertions then fail on the file's CONTENT, which is the defect.
    """
    import inspect
    sources, bo, cdx, tickers = _pool(n_pairs)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(co._tu, 'EVIDENCE_DIR', str(tmp_path))
    monkeypatch.setattr(co, '_load_sector_map',
                        lambda *a, **k: {s: 'Technology' for s in sources})
    monkeypatch.setattr(co, '_load_industry_map',
                        lambda *a, **k: {s: 'Software' for s in sources})
    kw = {}
    if label != '__DEFAULT__' and 'replay_label' in inspect.signature(
            co.partition_universe).parameters:
        kw['replay_label'] = label
    return co.partition_universe(bo, cdx, tickers, mcap_floor=25e6, cohort_head=25, **kw)


def _today():
    return pd.Timestamp.today().strftime('%Y-%m-%d')


def _prod(tmp_path, kind):
    return tmp_path / ('%s_%s.csv' % (kind, _today()))


def _replay_dir(tmp_path):
    #  READ FROM THE CONSTANT, not spelled.  It has already moved once -- `output/replay`
    #  -> `replay_evidence`, because `output/` ships whole through a recursive `copytree`
    #  (reviewer S2-2) -- and a literal here would have quietly kept passing by looking in
    #  a directory nothing writes to any more.
    return tmp_path / co.REPLAY_EVIDENCE_SUBDIR


# =========================================================================== #
#  1.  THE PRODUCTION ARTIFACT SURVIVES A REPLAY PASS                          #
# =========================================================================== #

def test_a_replay_pass_CANNOT_OVERWRITE_the_runs_DEDUP_REPORT(tmp_path, monkeypatch):
    """*** THE DECISIVE ONE.  Production carve, then a replay carve on a bigger pool. ***

    Exactly the 2026-09-01 sequence, in miniature: the run carves and writes its evidence,
    then an offline pass carves a DIFFERENT (larger) pool.  The production file must be
    byte-unchanged afterwards and must still hold the run's own collapse count.

    On the unfixed function the second pass writes the same path, so the file the run is
    named for describes the replay pool -- and this fails on both the byte comparison and
    the row count, not on a missing keyword.
    """
    part = _carve(monkeypatch, tmp_path, n_pairs=3, label=None)
    prod = _prod(tmp_path, 'DedupSurvivorReport')
    assert prod.exists(), 'the production carve wrote no dedup report'
    before = io.open(str(prod), 'rb').read()
    n_collapsed = part['diagnostics']['dedup']['n_collapsed']
    assert n_collapsed == 3, n_collapsed              # the fixture must actually collapse

    #  ... and now the replay pass, on a pool that collapses a DIFFERENT number.
    replay = _carve(monkeypatch, tmp_path, n_pairs=7, label='depthgrid_buy2021')
    assert replay['diagnostics']['dedup']['n_collapsed'] == 7

    after = io.open(str(prod), 'rb').read()
    assert after == before, (
        'a replay pass overwrote the run own dedup report: %d bytes -> %d bytes'
        % (len(before), len(after)))
    assert len(pd.read_csv(str(prod))) == n_collapsed

    #  the replay evidence still EXISTS -- it is moved, not suppressed -- under its own name
    got = sorted(p.name for p in _replay_dir(tmp_path).glob('DedupSurvivorReport_*.csv'))
    assert got == ['DedupSurvivorReport_%s_replay_depthgrid_buy2021.csv' % _today()], got
    assert len(pd.read_csv(str(_replay_dir(tmp_path) / got[0]))) == 7


def test_the_PRODUCTION_dedup_report_ROW_COUNT_IS_the_runs_OWN_COLLAPSE_COUNT(
        tmp_path, monkeypatch, capsys):
    """THE CHECK THAT WOULD HAVE CAUGHT THIS FROM THE LOG ALONE, now printed on one line.

    The report holds one row per DROPPED line, so `rows == n_collapsed` for whichever pass
    wrote it.  On the 09-01 log those two numbers read 294 (line 259) and 666 (the shipped
    file) and NOTHING put them side by side -- the writer's line named the path and no
    count at all.  It now prints both, so a future clobber is a contradiction on the face
    of the log rather than a comparison nobody made.

    Pre-fix this fails on the log line, which carried neither number.
    """
    part = _carve(monkeypatch, tmp_path, n_pairs=4, label=None)
    n = part['diagnostics']['dedup']['n_collapsed']
    rows = len(pd.read_csv(str(_prod(tmp_path, 'DedupSurvivorReport'))))
    assert rows == n == 4, (rows, n)
    out = capsys.readouterr().out
    assert 'carveOut dedup: 14 lines -> 10 issuers (collapsed 4)' in out, out[-1500:]
    assert '(4 row(s); this pass collapsed 4)' in out, out[-1500:]


def test_a_replay_pass_CANNOT_OVERWRITE_the_runs_CURRENCY_FLOOR_FLIPS(tmp_path,
                                                                      monkeypatch):
    """THE SECOND COLLIDING ARTIFACT, and it is the only other one.

    Counted on the 09-01 log: `currency-floor flip list written to` appears ELEVEN times
    and `traded-value floor list written to` ONCE.

    *** AND THE COLLISION SET IS THREE, NOT TWO -- THIS DOCSTRING GOT IT WRONG AND NAMED
    THE THIRD ONE AS SAFE (reviewer, S2-1, 2026-09-07). ***
    `ReportingFrequencyConflicts_<date>.csv` was written TWICE on that run, from two
    PRODUCTION passes (`getData_fmp:323` at log line 95, 2 rows over 5,108 sources;
    `postBo:328` at line 247, 1 row over 4,961) -- so `replay_label` never reached it and
    the second silently destroyed the first.  It cost the only record of `IXHL`.  It is
    fixed in `reporting_period._write_conflict_csv` by a SCOPE label, not here, and it is
    covered by `test_reporting_period_recency.
    test_every_site_that_writes_the_CONFLICT_CSV_writes_a_DISTINCT_NAME`.

    THE REST OF THE SET, re-counted: `DelistedPrune`, `MeanBarCalibration`,
    `AdHocPenaltyBucket`, `MissingDataFillReport`, `ShareCapReport`,
    `Stage1VetoEjections`, `VendorContaminationFlags`, `CurrencyExclusionStatus`,
    `ExcludedShareClasses`, `removed_data_quality` and `InputSanityRefusals` are each
    written once, in the pre-analysis phase, by a writer the analysis suite does not
    re-enter.  So the two in THIS function are `{DedupSurvivorReport, CurrencyFloorFlips}`
    -- which is all this test can speak for.

    NOTE THE DIFFERENT BASE: this writer resolves against the CWD, not `EVIDENCE_DIR`.  An
    earlier version of this docstring called it "the one evidence writer register Q-29
    never moved" and that was WRONG (reviewer, S2-1): `reporting_period._write_conflict_csv`
    is a second.  Both are aimed at `tmp_path` here, and the CWD gap is a flagged finding,
    not something this change alters.
    """
    _carve(monkeypatch, tmp_path, n_pairs=2, label=None)
    prod = _prod(tmp_path, 'CurrencyFloorFlips')
    assert prod.exists()
    before = io.open(str(prod), 'rb').read()

    _carve(monkeypatch, tmp_path, n_pairs=5, label='refit_2022-12-30')
    assert io.open(str(prod), 'rb').read() == before, \
        'a replay pass overwrote the run own currency-floor flip list'
    assert (_replay_dir(tmp_path)
            / ('CurrencyFloorFlips_%s_replay_refit_2022-12-30.csv' % _today())).exists()


# =========================================================================== #
#  2.  THE DEFAULT IS THE SAFE DIRECTION                                       #
# =========================================================================== #

def test_the_DEFAULT_writes_the_REPLAY_path_so_a_FORGETFUL_caller_cannot_clobber(
        tmp_path, monkeypatch):
    """THE INVERSION IS THE SAFETY PROPERTY, so it gets its own test.

    `dollarvol_floor` already works this way and `partition_universe`'s docstring records
    why: an earlier cut of that guard keyed on `coverage_scope is not None` and was WRONG,
    because `refit.py` carves a point-in-time pool without passing a scope.  Keying on a
    property of the CALLER'S ARGUMENTS is a heuristic; an explicit opt-out is not.

    So a caller that passes NOTHING must get the replay path.  The ugly
    `_replay_unlabelled` name is deliberate -- it is visible, and it is not the run's file.
    """
    _carve(monkeypatch, tmp_path, n_pairs=3)                    # no replay_label at all
    assert not _prod(tmp_path, 'DedupSurvivorReport').exists(), (
        'the DEFAULT wrote the production filename -- a new offline caller can clobber '
        'the run evidence by forgetting a parameter')
    assert not _prod(tmp_path, 'CurrencyFloorFlips').exists()
    got = sorted(p.name for p in _replay_dir(tmp_path).glob('*.csv'))
    assert got == ['CurrencyFloorFlips_%s_replay_unlabelled.csv' % _today(),
                   'DedupSurvivorReport_%s_replay_unlabelled.csv' % _today()], got


@pytest.mark.parametrize('label,expect', [
    ('depthgrid_buy2021_w-default_veto1', 'depthgrid_buy2021_w-default_veto1'),
    ('refit_2022-12-30', 'refit_2022-12-30'),
    ('a/b\\c:d', 'a-b-c-d'),
    ('', 'unlabelled'),
    ('///', 'unlabelled'),
    ('x' * 80, 'x' * 48),
])
def test_a_LABEL_CANNOT_BECOME_A_PATH_or_an_empty_basename(label, expect):
    """A label arrives from an anchor id, a weights mode or a saved-pickle date string.

    A `/` in a basename is a directory that does not exist, i.e. a silent write failure
    inside a `try/except` that prints ONE WARNING line -- the failure mode the traded-value
    floor's own comment calls "the worst available", because the banner then claims a cut
    the file naming it does not record.  An EMPTY label would collide across callers, which
    is the bug being fixed.  Neither is reachable.
    """
    p = co.evidence_csv_path('DedupSurvivorReport', label, base_dir='',
                             stamp='2026-09-01')
    assert os.path.basename(p) == \
        'DedupSurvivorReport_2026-09-01_replay_%s.csv' % expect
    assert os.path.dirname(p) == co.REPLAY_EVIDENCE_SUBDIR


def test_the_PRODUCTION_path_is_UNCHANGED_from_what_the_writers_used_to_build():
    """The production filename is load-bearing OUTSIDE this repo's code.

    `Sbocker.allowlist_patterns` and `conftest._EVIDENCE_GLOBS` both carry live top-level
    globs for it, `exclusions.py` cites `DedupSurvivorReport_2026-08-13.csv` as the
    provenance of a hand-curated exclusion, and every historical artifact on Drive is named
    this way.  A fix that renamed the production file would have broken the transfer and
    orphaned the history.
    """
    assert co.evidence_csv_path('DedupSurvivorReport', None, base_dir='/base',
                                stamp='2026-09-01') == os.path.join(
        '/base', 'DedupSurvivorReport_2026-09-01.csv')
    #  ... and the CWD-based writer keeps its bare relative name, byte for byte
    assert co.evidence_csv_path('CurrencyFloorFlips', None, base_dir='',
                                stamp='2026-09-01') == 'CurrencyFloorFlips_2026-09-01.csv'


# =========================================================================== #
#  3.  NO WRITER AND NO CALLER MAY RE-OPEN THE HOLE                            #
# =========================================================================== #

def _partition_universe_ast():
    tree = ast.parse(io.open(os.path.join(REPO, 'carveOut.py'),
                             encoding='utf-8').read())
    return next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == 'partition_universe')


def test_EVERY_evidence_writer_in_partition_universe_goes_through_evidence_csv_path():
    """The next dated writer added to this function must not build its own path.

    Asserted on the AST because the failure is a path STRING, and a `%Y-%m-%d` format built
    inline is exactly what all three writers did.  Three `to_csv` calls, three
    `evidence_csv_path` calls, and no surviving date format inside the function.
    """
    fn = _partition_universe_ast()
    to_csv = [n for n in ast.walk(fn)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr == 'to_csv']
    helper = [n for n in ast.walk(fn)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
              and n.func.id == 'evidence_csv_path']
    assert len(to_csv) == 3, 'a to_csv was added or removed -- re-check its path'
    assert len(helper) == len(to_csv), (
        '%d evidence file(s) written, %d routed through evidence_csv_path'
        % (len(to_csv), len(helper)))
    literals = [n.value for n in ast.walk(fn)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not [s for s in literals if '%Y-%m-%d' in s], (
        'a date stamp is still built inside partition_universe: %s'
        % [s for s in literals if '%Y-%m-%d' in s])
    assert not [s for s in literals if s.endswith('_%s.csv')], (
        'an evidence filename is still built inside partition_universe')


def _callers():
    """(relpath, lineno, kwarg-names) for every `*.partition_universe(...)` in the repo,
    excluding test modules -- a test inherits the replay default and that is correct."""
    out = []
    for dirpath, dirnames, filenames in os.walk(REPO):
        dirnames[:] = [d for d in dirnames
                       if d not in ('__pycache__', '_quarantine', '.git', 'output',
                                    'results', 'presentations', 'logs', 'temp')]
        for f in filenames:
            if not f.endswith('.py') or f.startswith('test_'):
                continue
            p = os.path.join(dirpath, f)
            try:
                tree = ast.parse(io.open(p, encoding='utf-8', errors='replace').read())
            except SyntaxError:
                continue
            for n in ast.walk(tree):
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr == 'partition_universe'):
                    out.append((os.path.relpath(p, REPO).replace('\\', '/'), n.lineno,
                                [k.arg for k in n.keywords], n))
    return out


def test_EVERY_production_and_ANALYSIS_caller_STATES_which_it_is():
    """Nobody in the shipping code may leave `replay_label` to the default.

    The default protects the ARTIFACT; it does not make the caller correct.  A pass that
    silently writes `..._replay_unlabelled.csv` is one whose evidence collides with every
    other unlabelled pass -- Q-93 rebuilt inside the replay namespace, which is why the
    depth grid's label carries the anchor AND the config (the 09-01 log carves
    buy2020/21/22 twice, once per veto basis).
    """
    callers = _callers()
    assert len(callers) >= 5, callers
    missing = [(f, ln) for f, ln, kws, _ in callers if 'replay_label' not in kws]
    assert not missing, 'partition_universe caller(s) with no stated label: %s' % missing


def test_EXACTLY_ONE_caller_claims_to_be_the_PRODUCTION_RUN():
    """`replay_label=None` is the claim on `DedupSurvivorReport_<date>.csv`.

    Two callers making it would be the defect back, with a nicer parameter name.  It must
    be `postBo.postBoWrapper` and nothing else -- the same call site that is the sole
    opt-in for the traded-value floor, and for the same reason: it is the production
    scoring seam.
    """
    prod = [(f, ln) for f, ln, kws, n in _callers()
            if any(k.arg == 'replay_label'
                   and isinstance(k.value, ast.Constant) and k.value.value is None
                   for k in n.keywords)]
    assert len(prod) == 1, 'callers claiming to be the production run: %s' % prod
    assert prod[0][0] == 'postBo.py', prod[0]


# =========================================================================== #
#  4.  WHERE THE REPLAY FILES GO, AND WHERE THEY DO NOT                        #
# =========================================================================== #

def test_the_replay_DIRECTORY_does_NOT_REACH_DRIVE_asserted_on_the_REAL_TRANSFER(
        tmp_path, monkeypatch):
    """*** THE PREVIOUS VERSION OF THIS TEST WAS INERT AND THE FIX IT DEFENDED WAS WRONG
    (reviewer, S2-2, 2026-09-07 -- logged instance #36). ***

    What it used to assert: `carveOut.REPLAY_EVIDENCE_SUBDIR not in Sbocker_source`, with
    the constant being `output\\replay`.  Two failures, and the second is the serious one:

      1. IT COULD NOT FAIL.  The needle was a BACKSLASH `os.path.join` spelling nobody
         writes in source; a forward-slash pattern or an `os.path.join('output','replay')`
         both sailed past it.  A substring test against a path spelling is not a test of a
         transfer.
      2. IT LOOKED AT THE WRONG MECHANISM ENTIRELY.  `Sbocker.allowlist_dirs` contains
         `'output'` and the copy is `shutil.copytree(dirpat, ..., ignore=_ignore_denied,
         dirs_exist_ok=True)` -- RECURSIVE, and `_ignore_denied` skips directories
         (`if os.path.isdir(full): continue`) so it only ever drops DENIED FILES.  So the
         ~20 replay CSVs per run WOULD have shipped, into `pipeline/output/replay/` on
         Drive -- exactly the outcome the refusal argued against.  Empirically confirmed on
         the CEO's Drive: `pipeline/output/FxRates_2026-09-01.csv` can only have arrived
         through that branch.  The glob argument answered a question nobody was asking.

    THE FIX: the directory moved OUT from under `output/` to a root-level
    `replay_evidence/`, which is in neither `allowlist_dirs` nor any `allowlist_patterns`
    glob.  THE TEST NOW RESOLVES WHAT THE REAL FUNCTION ACTUALLY COPIES -- a tree is built,
    `Sbocker.transfer_outputs_to_drive` is run against it, and the destination is walked.
    No substring anywhere.

    THE CONTROLS ARE THE POINT.  A test that only asserts an absence passes when the
    transfer is broken and copies nothing, so the same run must also prove that a root-level
    production evidence CSV DOES travel and that a file inside `output/` DOES travel --
    the latter being the very recursion that made the first fix wrong.
    """
    import Sbocker

    src = tmp_path / 'repo'
    dest = tmp_path / 'drive'
    (src / 'output').mkdir(parents=True)
    (src / 'logs').mkdir()
    (src / co.REPLAY_EVIDENCE_SUBDIR).mkdir()

    prod = 'DedupSurvivorReport_2026-09-01.csv'
    in_output = os.path.join('output', 'DedupSurvivorReport_2026-08-08.csv')
    replay = os.path.join(co.REPLAY_EVIDENCE_SUBDIR,
                          'DedupSurvivorReport_2026-09-01_replay_depthgrid_buy2021.csv')
    for rel in (prod, in_output, replay):
        io.open(str(src / rel), 'w', encoding='utf-8').write('dropped,survivor\nA,B\n')

    monkeypatch.chdir(src)
    res = Sbocker.transfer_outputs_to_drive(
        str(dest), {'datasource': 'fmp', 'tickerfilter': 'stock_CUR6K'}, verbose=False)
    assert res['status'] in ('success', 'warning'), res

    landed = set()
    for root, _dirs, files in os.walk(str(dest)):
        for f in files:
            landed.add(os.path.relpath(os.path.join(root, f), str(dest)).replace('\\', '/'))

    #  CONTROL 1 -- the PRODUCTION evidence file still travels.  If this fails the test is
    #  measuring a broken transfer, not an exclusion.
    assert prod in landed, ('the production dedup report stopped shipping: %s'
                            % sorted(landed))
    #  CONTROL 2 -- `output/` really is copied RECURSIVELY, which is what made
    #  `output/replay/` the wrong home.  This is the mechanism, asserted rather than read.
    assert in_output.replace('\\', '/') in landed, (
        'output/ did not ship recursively -- re-check the copytree argument in S2-2 before '
        'trusting the exclusion below: %s' % sorted(landed))
    #  THE ASSERTION -- no replay artifact reached Drive, under any path.
    leaked = sorted(n for n in landed if '_replay_' in n
                    or n.startswith(co.REPLAY_EVIDENCE_SUBDIR.replace('\\', '/') + '/'))
    assert not leaked, (
        'replay evidence reached the transfer: %s. It must not -- ~20 near-identical files '
        'per run beside the production one, in the folder the CEO opens to read the run\'s '
        'evidence, is "two files for one fact" at the file level.' % leaked)


def test_the_replay_directory_is_in_NEITHER_transfer_list(tmp_path):
    """The structural companion, and it names WHY the exclusion holds.

    The driven test above proves the current behaviour; this one pins the two properties it
    rests on, so a future `allowlist_dirs.append('replay_evidence')` is a red suite and not
    a silent regression.  `allowlist_dirs` is read by walking the real function's source for
    the literal list -- the module builds it inside `transfer_outputs_to_drive`, so it is
    not importable as a constant.
    """
    import ast
    import fnmatch
    import Sbocker

    tree = ast.parse(io.open(os.path.join(REPO, 'Sbocker.py'), encoding='utf-8').read())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
              and n.name == 'transfer_outputs_to_drive')
    lists = {}
    for node in ast.walk(fn):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.List)):
            lists[node.targets[0].id] = [e.value for e in node.value.elts
                                         if isinstance(e, ast.Constant)]
    dirs = lists.get('allowlist_dirs')
    pats = lists.get('allowlist_patterns')
    assert dirs and pats, sorted(lists)

    #  (a) the replay directory is not itself shipped, and is not INSIDE anything shipped --
    #  the second half is the one `output/replay/` failed.
    rep = co.REPLAY_EVIDENCE_SUBDIR.replace('\\', '/')
    for d in dirs:
        d = d.replace('\\', '/').rstrip('/')
        assert rep != d and not rep.startswith(d + '/'), (
            '%r ships whole (recursively), so %r inside it would travel' % (d, rep))
    #  (b) no top-level pattern resolves into it.  `glob.glob` does not descend, so a
    #  pattern only reaches this directory if it NAMES it -- which is what to check.
    for p in pats:
        assert not p.replace('\\', '/').startswith(rep + '/'), p
    #  ... and the production basenames DO still have their patterns, which is the thing
    #  that must not be traded away for the exclusion.
    for kind in ('DedupSurvivorReport', 'CurrencyFloorFlips'):
        base = os.path.basename(co.evidence_csv_path(kind, None, base_dir='',
                                                     stamp='2026-09-01'))
        assert any(fnmatch.fnmatch(base, p) for p in pats), (
            '%s lost its transfer pattern -- the PRODUCTION file must still ship' % kind)
    assert Sbocker is not None


def test_the_REPO_WRITE_GUARD_covers_the_replay_directory():
    """A NEW DROPPING CLASS, FOUND BY RUNNING THE SUITE AND STATED RATHER THAN SMOOTHED.

    RULE E is keyed on a BASENAME at the repo ROOT, so it did not reach `output/replay/`.
    `test_universes.py` isolates by `chdir` alone and its fixtures carve a 1,000-name pool,
    so before the guard was extended one run of that file dropped a 13.6 MB
    `DedupSurvivorReport_<today>_replay_unlabelled.csv` into the repo.  Under the OLD code
    that same write went to the repo ROOT and RULE E refused it -- the writer's `except`
    turned the refusal into a one-line WARNING, which is why nothing ever showed it.  So
    moving the path moved it OUT of the guard, and the guard was extended to follow.
    """
    import conftest as cf
    why = cf._guard_classify(
        os.path.join(REPO, co.REPLAY_EVIDENCE_SUBDIR, 'DedupSurvivorReport_x.csv'),
        'write')
    assert why and 'RULE E' in why, why
    #  ... and it is a DIRECTORY rule, so a kind nobody has added yet is covered too
    why2 = cf._guard_classify(
        os.path.join(REPO, co.REPLAY_EVIDENCE_SUBDIR, 'SomeFutureReport_x.csv'), 'write')
    assert why2 and 'RULE E' in why2, why2
    #  ... and it does not reach outside the repo, where every tmp_path write lives
    assert cf._guard_classify(
        os.path.join('C:' + os.sep, 'tmp', 'output', 'replay', 'x.csv'), 'write') is None

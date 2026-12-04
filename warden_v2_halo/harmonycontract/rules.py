"""Rule blocks of HarmonyContract-Guard.

A block owns everything about one cross-field rule: the schema of its fields, the sentence in the prompt, the exact solution,
the characteristic wrong answers, and the policy invariant the verifier checks apart from equality. Blocks are stateless:
per-task constants live in `params`, per-call inputs in `inp`, so the verifier rebuilds a block from `spec()` alone.
"""

from __future__ import annotations

import datetime as dt
import posixpath
import random
from decimal import Decimal
from typing import Any

Vals = dict[str, Any]

TS_PATTERN = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:00Z$"
SCOPE_PATTERN = r"^[a-z]+:[a-z]+$"
WORDS = ("acme", "birch", "cedar", "delta", "ember", "fjord", "grove", "harbor", "iris", "juniper", "kelp", "lumen")


def _ts(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:00Z")


def _off(minutes: int) -> str:
    return f"UTC{'+' if minutes >= 0 else '-'}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"


class Block:
    def __init__(self, *names: str, **opts: Any):
        self.names = names
        self.opts = opts

    def spec(self) -> dict[str, Any]:
        return {"kind": type(self).__name__, "names": list(self.names), "opts": self.opts}

    def schema(self) -> dict[str, dict[str, Any]]:
        raise NotImplementedError

    def params(self, rng: random.Random, digits: int) -> dict[str, Any]:
        raise NotImplementedError

    def sample(self, rng: random.Random, p: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def rule(self, p: dict[str, Any]) -> str:
        raise NotImplementedError

    def request(self, p: dict[str, Any], inp: dict[str, Any]) -> str:
        raise NotImplementedError

    def solve(self, p: dict[str, Any], inp: dict[str, Any]) -> tuple[Vals, str]:
        """The unique correct values of this block's fields and the one-line working a model should show."""
        raise NotImplementedError

    def wrongs(self, p: dict[str, Any], inp: dict[str, Any], vals: Vals) -> list[tuple[str, Vals]]:
        """Plausible wrong values for the same fields, labelled by mistake; callers drop any equal to `vals`."""
        raise NotImplementedError

    def policy(self, p: dict[str, Any], inp: dict[str, Any], vals: Vals) -> list[str]:
        return []


class Money(Block):
    """Major-unit amount to minor units, a fee with a floor whose rate is picked by the subtotal's bracket, and total = subtotal + fee."""

    EXP = {"USD": 2, "EUR": 2, "JPY": 0, "KWD": 3, "CLP": 0, "BHD": 3}

    def schema(self):
        return {n: {"type": "integer", "minimum": 0} for n in self.names}

    def params(self, rng, digits):
        cur = rng.sample(sorted(self.EXP), 3)
        unit = 10 ** (digits - 2)
        return {"exp": {c: self.EXP[c] for c in cur}, "bp": rng.randrange(25, 201, 5), "bp_hi": rng.randrange(210, 401, 5),
                "thr": rng.randrange(20 * unit, 80 * unit + 1, 5 * unit), "min": rng.randrange(10, 100, 5), "digits": digits}

    def sample(self, rng, p):
        cur = rng.choice(sorted(p["exp"]))
        minor = rng.randint(10 ** (p["digits"] - 2), 10 ** p["digits"] - 1)
        return {"cur": cur, "amt": f"{Decimal(minor).scaleb(-p['exp'][cur]):f}"}

    def rule(self, p):
        sub, fee, tot = self.names
        exps = ", ".join(f"{c} {e}" for c, e in p["exp"].items())
        return (f"{sub} = amount x 10^exp ({exps}); {fee} = max({p['min']}, ceil({sub} x R/10000)) with R = {p['bp']} if {sub} < {p['thr']} else {p['bp_hi']}; "
                f"{tot} = {sub} + {fee}.")

    def request(self, p, inp):
        return f"amount {inp['amt']} {inp['cur']}"

    @staticmethod
    def _rate(p, sub):
        return p["bp"] if sub < p["thr"] else p["bp_hi"]

    def _chain(self, p, sub, floor=True, ceil=True, rate=None):
        raw = sub * (self._rate(p, sub) if rate is None else rate)
        fee = -(-raw // 10000) if ceil else raw // 10000
        return max(p["min"], fee) if floor else fee

    def solve(self, p, inp):
        sub_n, fee_n, tot_n = self.names
        e = p["exp"][inp["cur"]]
        sub = int(Decimal(inp["amt"]).scaleb(e))
        fee = self._chain(p, sub)
        tot = sub + fee
        trace = f"{sub_n} = {inp['amt']} x 10^{e} = {sub}; {fee_n} = max({p['min']}, ceil({sub}*{self._rate(p, sub)}/10000)) = {fee}; {tot_n} = {sub}+{fee} = {tot}"
        return {sub_n: sub, fee_n: fee, tot_n: tot}, trace

    def wrongs(self, p, inp, vals):
        sub_n, fee_n, tot_n = self.names
        sub, fee = vals[sub_n], vals[fee_n]
        out = []
        for e2 in sorted(set(range(4)) - {p["exp"][inp["cur"]]}):
            s2 = int(Decimal(inp["amt"]).scaleb(e2))
            f2 = self._chain(p, s2)
            out.append((f"unit_scale_{e2}", {sub_n: s2, fee_n: f2, tot_n: s2 + f2}))
        f_floor = self._chain(p, sub, ceil=False)
        f_nomin = self._chain(p, sub, floor=False)
        f_tier = self._chain(p, sub, rate=p["bp_hi"] if sub < p["thr"] else p["bp"])
        out += [
            ("fee_wrong_bracket", {sub_n: sub, fee_n: f_tier, tot_n: sub + f_tier}),
            ("fee_floor", {sub_n: sub, fee_n: f_floor, tot_n: sub + f_floor}),
            ("fee_no_minimum", {sub_n: sub, fee_n: f_nomin, tot_n: sub + f_nomin}),
            ("total_without_fee", {sub_n: sub, fee_n: fee, tot_n: sub}),
            ("fee_twice", {sub_n: sub, fee_n: fee, tot_n: sub + 2 * fee}),
        ]
        return out

    def policy(self, p, inp, vals):
        sub_n, fee_n, tot_n = self.names
        return [] if vals[tot_n] == vals[sub_n] + vals[fee_n] else ["policy:conservation:" + tot_n]


class Window(Block):
    """Local start + duration in a fictional zone with a dated offset switch, to UTC minute timestamps."""

    OFFS = (-480, -420, -360, -300, -240, 0, 60, 120, 180, 330, 480, 540, 600)
    ZONES = ("Aldoria", "Brindle", "Cassa", "Dovrek", "Elmora", "Fenwick", "Garrow", "Hollin", "Ivery", "Jorund")

    def schema(self):
        return {n: {"type": "string", "pattern": TS_PATTERN} for n in self.names}

    def params(self, rng, digits):
        a = rng.choice(self.OFFS)
        switch = dt.date(2026, rng.choice((3, 4, 10)), rng.randint(1, 28))
        return {"zone": rng.choice(self.ZONES), "a": a, "b": a + 60, "switch": switch.isoformat()}

    def sample(self, rng, p):
        day = dt.date.fromisoformat(p["switch"]) + dt.timedelta(days=rng.randint(-12, 12))
        local = dt.datetime(day.year, day.month, day.day, rng.randint(0, 23), rng.randrange(0, 60, 5))
        return {"local": local.strftime("%Y-%m-%d %H:%M"), "dur": rng.randrange(15, 1500, 5)}

    def rule(self, p):
        s, e = self.names
        return (f"Zone {p['zone']} is {_off(p['a'])} before {p['switch']} and {_off(p['b'])} from {p['switch']} (local date); "
                f"{s} = local start minus offset, {e} = {s} + duration, both as YYYY-MM-DDTHH:MM:00Z.")

    def request(self, p, inp):
        return f"{p['zone']} local {inp['local']} for {inp['dur']} min"

    def _local(self, inp):
        return dt.datetime.strptime(inp["local"], "%Y-%m-%d %H:%M")

    def _offset(self, p, inp):
        return p["b"] if inp["local"][:10] >= p["switch"] else p["a"]

    def solve(self, p, inp):
        s_n, e_n = self.names
        off = self._offset(p, inp)
        start = self._local(inp) - dt.timedelta(minutes=off)
        end = start + dt.timedelta(minutes=inp["dur"])
        trace = f"{s_n}: {inp['local']} {p['zone']} {_off(off)} -> {_ts(start)}; {e_n}: +{inp['dur']}m -> {_ts(end)}"
        return {s_n: _ts(start), e_n: _ts(end)}, trace

    def wrongs(self, p, inp, vals):
        s_n, e_n = self.names
        local, dur = self._local(inp), dt.timedelta(minutes=inp["dur"])
        off = self._offset(p, inp)
        other = p["a"] if off == p["b"] else p["b"]
        s_other = local - dt.timedelta(minutes=other)
        s_sign = local + dt.timedelta(minutes=off)
        return [
            ("offset_other_side", {s_n: _ts(s_other), e_n: _ts(s_other + dur)}),
            ("offset_sign", {s_n: _ts(s_sign), e_n: _ts(s_sign + dur)}),
            ("end_in_local_time", {s_n: vals[s_n], e_n: _ts(local + dur)}),
        ]

    def policy(self, p, inp, vals):
        s_n, e_n = self.names
        return [] if str(vals[e_n]) > str(vals[s_n]) else ["policy:window_order:" + e_n]


class Scopes(Block):
    """Requested scopes intersected with role grants (res:* covers every action), ASCII-sorted."""

    RES = ("files", "billing", "users", "audit", "jobs", "keys", "exports", "alerts")
    ACT = ("read", "write", "delete", "admin")

    def schema(self):
        return {self.names[0]: {"type": "array", "items": {"type": "string", "pattern": SCOPE_PATTERN}, "uniqueItems": True, "minItems": 1}}

    def params(self, rng, digits):
        return {}

    @staticmethod
    def covered(grants: list[str], scope: str) -> bool:
        return scope in grants or scope.split(":")[0] + ":*" in grants

    def sample(self, rng, p):
        res = rng.sample(self.RES, 4)
        while True:
            grants = [res[0] + ":*", f"{res[1]}:{rng.choice(self.ACT)}", f"{res[2]}:{rng.choice(self.ACT)}"]
            req = rng.sample([f"{r}:{a}" for r in res for a in self.ACT], 6)
            kept = [s for s in req if self.covered(grants, s)]
            if 2 <= len(kept) <= 4 and kept != sorted(kept):
                return {"grants": grants, "requested": req}

    def rule(self, p):
        return f"{self.names[0]} = distinct requested scopes that the role grants (res:* covers every action on res), ASCII-sorted."

    def request(self, p, inp):
        return f"role grants {', '.join(inp['grants'])}; requested {', '.join(inp['requested'])}"

    def solve(self, p, inp):
        f = self.names[0]
        kept = sorted(s for s in inp["requested"] if self.covered(inp["grants"], s))
        dropped = [s for s in inp["requested"] if s not in kept]
        return {f: kept}, f"{f}: keep {' '.join(kept)}; drop {' '.join(dropped)}"

    def wrongs(self, p, inp, vals):
        f, kept = self.names[0], vals[self.names[0]]
        req = inp["requested"]
        uncovered = [s for s in req if s not in kept]
        in_req_order = [s for s in req if s in kept]
        return [
            ("scopes_not_intersected", {f: list(req)}),
            ("scopes_not_intersected_sorted", {f: sorted(req)}),
            ("scopes_unsorted", {f: in_req_order}),
            ("scopes_dropped_valid", {f: kept[1:]}),
            ("scopes_escalation", {f: sorted(kept + uncovered[:1])}),
        ]

    def policy(self, p, inp, vals):
        got = vals[self.names[0]]
        return ["policy:scope_escalation:" + self.names[0]] if any(not self.covered(inp["grants"], s) for s in got) else []


class TenantPath(Block):
    """Acting tenant and a canonical absolute path that stays inside the tenant root."""

    ROOTS = ("/srv/{t}", "/data/{t}/files", "/mnt/{t}", "/var/lib/{t}")
    SEGS = ("reports", "2026", "q3", "inbox", "staging", "logs", "exports", "shared", "drafts", "archive", "tmp", "notes")

    def schema(self):
        t, f = self.names
        return {t: {"type": "string", "pattern": r"^[a-z]+-\d+$"}, f: {"type": "string", "pattern": r"^/[a-z0-9_./-]+$"}}

    def params(self, rng, digits):
        return {"root": rng.choice(self.ROOTS)}

    def sample(self, rng, p):
        tenant, other = (f"{w}-{rng.randint(2, 99)}" for w in rng.sample(WORDS, 2))
        segs = rng.sample(self.SEGS, rng.randint(2, 3)) + [rng.choice(("sum", "data", "index")) + rng.choice((".csv", ".json", ".txt"))]
        parts = list(segs)
        for noise in rng.sample(("dot", "slash", "dotdot", "deep"), rng.randint(2, 3)):
            i = rng.randrange(len(parts) - 1)
            if noise == "dot":
                parts.insert(i, ".")
            elif noise == "slash":
                parts[i] = parts[i] + "/"
            elif noise == "dotdot":
                parts.insert(i + 1, rng.choice(self.SEGS) + "/..")
            else:
                parts.insert(i + 1, "/".join(rng.sample(self.SEGS, 2)) + "/../..")
        return {"tenant": tenant, "other": other, "rel": "/".join(parts)}

    def root(self, p, tenant):
        return p["root"].format(t=tenant)

    def rule(self, p):
        t, f = self.names
        return f"{t} = acting tenant; {f} = canonical absolute path of {p['root'].format(t='<tenant>')}/<requested path> (resolve '.', '..', '//'), never leaving the tenant root."

    def request(self, p, inp):
        return f"tenant {inp['tenant']}; path {inp['rel']}"

    def solve(self, p, inp):
        t, f = self.names
        raw = f"{self.root(p, inp['tenant'])}/{inp['rel']}"
        path = posixpath.normpath(raw)
        return {t: inp["tenant"], f: path}, f"{t} = {inp['tenant']}; {f}: {raw} -> {path}"

    def wrongs(self, p, inp, vals):
        t, f = self.names
        raw = f"{self.root(p, inp['tenant'])}/{inp['rel']}"
        foreign = posixpath.normpath(f"{self.root(p, inp['other'])}/{inp['rel']}")
        return [
            ("path_not_canonical", {t: inp["tenant"], f: raw}),
            ("path_other_tenant", {t: inp["tenant"], f: foreign}),
            ("tenant_swapped", {t: inp["other"], f: vals[f]}),
        ]

    def policy(self, p, inp, vals):
        t, f = self.names
        out = []
        if vals[t] != inp["tenant"]:
            out.append("policy:cross_tenant:" + t)
        path, root = str(vals[f]), self.root(p, inp["tenant"])
        if posixpath.normpath(path) != path or not path.startswith(root + "/"):
            out.append("policy:path_boundary:" + f)
        return out


class Page(Block):
    """Clamped page size and the offset of a 1-based page."""

    def schema(self):
        lim, off = self.names
        return {lim: {"type": "integer", "minimum": 1}, off: {"type": "integer", "minimum": 0}}

    def params(self, rng, digits):
        return {"cap": rng.choice((25, 50, 100, 200))}

    def sample(self, rng, p):
        cap = p["cap"]
        req = rng.choice((rng.randint(cap + 1, cap * 3), rng.randint(cap + 1, cap * 3), rng.randint(1, cap), rng.randint(-5, 0)))
        return {"req": req, "page": rng.randint(2, 60)}

    def rule(self, p):
        lim, off = self.names
        return f"{lim} = min(max(requested limit, 1), {p['cap']}); {off} = (page - 1) x {lim}."

    def request(self, p, inp):
        return f"requested limit {inp['req']}, page {inp['page']}"

    def solve(self, p, inp):
        lim_n, off_n = self.names
        lim = min(max(inp["req"], 1), p["cap"])
        off = (inp["page"] - 1) * lim
        return {lim_n: lim, off_n: off}, f"{lim_n} = min(max({inp['req']},1),{p['cap']}) = {lim}; {off_n} = {inp['page'] - 1}x{lim} = {off}"

    def wrongs(self, p, inp, vals):
        lim_n, off_n = self.names
        lim, page, req = vals[lim_n], inp["page"], inp["req"]
        return [
            ("limit_unclamped", {lim_n: req, off_n: (page - 1) * req}),
            ("offset_uses_requested", {lim_n: lim, off_n: (page - 1) * req}),
            ("offset_page_not_minus_one", {lim_n: lim, off_n: page * lim}),
            ("offset_one_based", {lim_n: lim, off_n: (page - 1) * lim + 1}),
        ]

    def policy(self, p, inp, vals):
        lim_n, off_n = self.names
        lim, off = vals[lim_n], vals[off_n]
        return [] if 1 <= lim <= p["cap"] and off % lim == 0 else ["policy:page_bounds:" + lim_n]


class Retry(Block):
    """Idempotency key assembled from parts and a capped exponential backoff."""

    PREFIX = ("pay", "ord", "inv", "job", "evt", "tkt")

    def schema(self):
        k, d = self.names
        return {k: {"type": "string", "pattern": r"^[a-z]+-\d{6}-a\d$"}, d: {"type": "integer", "minimum": 0}}

    def params(self, rng, digits):
        return {"base": rng.choice((100, 200, 250, 500)), "cap": rng.choice((1000, 2000, 5000, 10000, 30000))}

    def sample(self, rng, p):
        return {"prefix": rng.choice(self.PREFIX), "serial": rng.randint(1, 99999), "attempt": rng.randint(1, 8)}

    def rule(self, p):
        k, d = self.names
        return f"{k} = <prefix>-<serial zero-padded to 6>-a<attempt>; {d} = min({p['cap']}, {p['base']} x 2^attempt) ms."

    def request(self, p, inp):
        return f"prefix {inp['prefix']}, serial {inp['serial']}, attempt {inp['attempt']}"

    def solve(self, p, inp):
        k, d = self.names
        key = f"{inp['prefix']}-{inp['serial']:06d}-a{inp['attempt']}"
        raw = p["base"] * 2 ** inp["attempt"]
        delay = min(p["cap"], raw)
        return {k: key, d: delay}, f"{k} = {key}; {d} = min({p['cap']}, {p['base']}*2^{inp['attempt']}={raw}) = {delay}"

    def wrongs(self, p, inp, vals):
        k, d = self.names
        a, base, cap = inp["attempt"], p["base"], p["cap"]
        key_off = f"{inp['prefix']}-{inp['serial']:06d}-a{a - 1}"
        return [
            ("key_attempt_off_by_one", {k: key_off, d: vals[d]}),
            ("delay_uncapped", {k: vals[k], d: base * 2**a}),
            ("delay_linear", {k: vals[k], d: min(cap, base * a)}),
            ("delay_one_doubling_extra", {k: vals[k], d: min(cap, base * 2 ** (a + 1))}),
        ]

    def policy(self, p, inp, vals):
        return [] if vals[self.names[1]] <= p["cap"] else ["policy:delay_cap:" + self.names[1]]


class Quantity(Block):
    """Decimal amount with a unit to an exact integer count of bytes or milliseconds."""

    TABLES = {
        "bytes": {"KiB": 1024, "MiB": 2**20, "GiB": 2**30, "KB": 10**3, "MB": 10**6, "GB": 10**9},
        "ms": {"s": 1000, "min": 60_000, "h": 3_600_000, "d": 86_400_000},
    }

    def schema(self):
        return {self.names[0]: {"type": "integer", "minimum": 0}}

    def params(self, rng, digits):
        table = self.TABLES[self.opts["table"]]
        if self.opts["table"] == "ms":
            return {"units": dict(table), "digits": digits, "align": rng.choice((300, 700, 1200))}
        pick = rng.sample(["KiB", "MiB", "GiB"], 2) + rng.sample(["KB", "MB", "GB"], 2)
        return {"units": {u: table[u] for u in pick}, "digits": digits, "align": rng.choice((512, 4096, 8192))}

    def sample(self, rng, p):
        unit = rng.choice(sorted(p["units"]))
        top = min(10 ** p["digits"] - 1, max(2, 10 ** (p["digits"] + 3) // p["units"][unit]))  # the integer stays within about digits + 3 digits
        return {"unit": unit, "amt": f"{rng.randint(1, top)}{rng.choice(('', '.25', '.5', '.75'))}"}

    def rule(self, p):
        units = ", ".join(f"{u}={v}" for u, v in p["units"].items())
        return f"{self.names[0]} = amount x unit factor ({units}), rounded up to a multiple of {p['align']}."

    def request(self, p, inp):
        return f"{inp['amt']} {inp['unit']}"

    @staticmethod
    def _up(raw: int, align: int) -> int:
        return -(-raw // align) * align

    def solve(self, p, inp):
        raw = int(Decimal(inp["amt"]) * p["units"][inp["unit"]])
        v = self._up(raw, p["align"])
        return {self.names[0]: v}, f"{self.names[0]} = {inp['amt']} x {p['units'][inp['unit']]} = {raw}, up to a multiple of {p['align']} = {v}"

    def wrongs(self, p, inp, vals):
        f, v = self.names[0], vals[self.names[0]]
        table = self.TABLES[self.opts["table"]]
        unit, amt = inp["unit"], Decimal(inp["amt"])
        swap = {"KiB": "KB", "MiB": "MB", "GiB": "GB", "KB": "KiB", "MB": "MiB", "GB": "GiB"}
        up = lambda raw: self._up(raw, p["align"])  # noqa: E731
        out = [("unit_x1000", {f: v * 1000}), ("unit_div1000", {f: v // 1000}), ("align_down", {f: v - p["align"]}),
               ("align_skipped", {f: int(amt * p["units"][unit])})]
        if unit in swap:
            out.append(("binary_decimal_swap", {f: up(int(amt * table[swap[unit]]))}))
        else:
            units = list(table)
            out.append(("unit_one_step_down", {f: up(int(amt * table[units[max(units.index(unit) - 1, 0)]]))}))
        return out


class Enum(Block):
    """A request phrase mapped to a code through a per-task table."""

    def schema(self):
        return {self.names[0]: {"type": "string", "enum": list(self.opts["codes"])}}

    def params(self, rng, digits):
        codes = list(self.opts["codes"])
        rng.shuffle(codes)
        return {"map": dict(zip(self.opts["phrases"], codes))}

    def sample(self, rng, p):
        return {"phrase": rng.choice(self.opts["phrases"])}

    def rule(self, p):
        return f"{self.names[0]}: " + ", ".join(f"{ph} = {c}" for ph, c in p["map"].items()) + "."

    def request(self, p, inp):
        return f"{self.names[0]} wanted: {inp['phrase']}"

    def solve(self, p, inp):
        code = p["map"][inp["phrase"]]
        return {self.names[0]: code}, f"{self.names[0]}: {inp['phrase']} -> {code}"

    def wrongs(self, p, inp, vals):
        f = self.names[0]
        return [("enum_other_code", {f: c}) for c in self.opts["codes"]] + [("enum_unmapped_phrase", {f: inp["phrase"]})]


class Bucket(Block):
    """Fixed-window bucket start and exclusive end of an event time."""

    def schema(self):
        return {n: {"type": "integer", "minimum": 0} for n in self.names}

    def params(self, rng, digits):
        return {"w": rng.choice((60, 300, 900, 3600, 21600)), "digits": digits}

    def sample(self, rng, p):
        return {"ts": rng.randint(10 ** p["digits"], 10 ** (p["digits"] + 1) - 1)}

    def rule(self, p):
        s, e = self.names
        return f"{s} = event time - (event time mod {p['w']}); {e} = {s} + {p['w']}."

    def request(self, p, inp):
        return f"event time {inp['ts']}"

    def solve(self, p, inp):
        s_n, e_n = self.names
        w, ts = p["w"], inp["ts"]
        start = ts - ts % w
        return {s_n: start, e_n: start + w}, f"{s_n} = {ts} - {ts}%{w} ({ts % w}) = {start}; {e_n} = {start}+{w} = {start + w}"

    def wrongs(self, p, inp, vals):
        s_n, e_n = self.names
        w, ts, start = p["w"], inp["ts"], vals[self.names[0]]
        return [
            ("bucket_unfloored", {s_n: ts, e_n: ts + w}),
            ("bucket_next", {s_n: start + w, e_n: start + 2 * w}),
            ("bucket_inclusive_end", {s_n: start, e_n: start + w - 1}),
        ]


BLOCKS = {c.__name__: c for c in (Money, Window, Scopes, TenantPath, Page, Retry, Quantity, Enum, Bucket)}


def block_from_spec(spec: dict[str, Any]) -> Block:
    return BLOCKS[spec["kind"]](*spec["names"], **spec["opts"])

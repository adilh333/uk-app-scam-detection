"""Seeded generator for a PaySim-schema extract of UK-style APP payments.

PaySim (Lopez-Rojas, Elmir, Axelsson, 2016) is a mobile-money simulator. Its
fraud flag is not authorised push-payment fraud, and its amounts are not GBP.
This generator keeps the PaySim columns so the same transform can be pointed
at a real extract, but the rows themselves are simulated Faster Payments:

* amounts are GBP
* timestamps replace the hourly `step`
* scam rows follow UK Finance APP typologies
* Confirmation of Payee is drawn from the documented table in ``config``

The same seed produces the same frame. Victim rates are enriched so a model
can be estimated; they are not UK Faster Payments base rates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from appfraud.config import (
    COP_DISTRIBUTIONS,
    DEFAULT_SCENARIO_QUOTAS,
    TYPICAL_TYPOLOGIES,
    WINDOW_START,
)
from appfraud.data.accounts import sort_code_and_account

FIRST_NAMES = (
    "Amira", "Owen", "Priya", "Jack", "Helen", "Noah", "Fatima", "George",
    "Lucy", "Hassan", "Chloe", "Daniel", "Mei", "Arthur", "Sophie", "Kwame",
    "Emily", "Ravi", "Grace", "Leo", "Hannah", "Yusuf", "Freya", "Callum",
)
LAST_NAMES = (
    "Khan", "Smith", "Patel", "Williams", "Brown", "Hussain", "Taylor", "Davies",
    "Wilson", "Ahmed", "Thomas", "Walker", "Green", "Hall", "Clarke", "Wright",
    "Edwards", "Baker", "Murphy", "Cooper",
)
COMPANIES = (
    "Northwind Energy", "Harbour Water", "Fairway Insurance", "Brightline Mobile",
    "Oak and Co Supplies", "Lakeside Lettings", "Redkite Broadband",
    "Pennine Office Supplies", "Hollyrent Properties", "Kindleford School",
    "Metro Vehicle Tax", "Quay Council Tax", "Hearth Gas Supply", "Nettle Mobile",
    "Lowfeld Storage", "Marlow Cleaning", "Ashford Commercial", "Bramble Payroll",
    "Cedar Stationery", "Dovetail Maintenance", "Elmfield Lettings", "Fox & Rye Legal",
    "Greyharbour Logistics", "Ivy Court Services",
)

_DAYTIME_WEIGHTS = np.array(
    [
        0.004, 0.003, 0.003, 0.003, 0.004, 0.008,
        0.020, 0.040,
        0.070, 0.080, 0.075, 0.070,
        0.065, 0.060, 0.055, 0.060,
        0.070, 0.075, 0.060, 0.040,
        0.025, 0.015, 0.008, 0.005,
    ],
    dtype=float,
)
_DAYTIME_WEIGHTS /= _DAYTIME_WEIGHTS.sum()


@dataclass
class Payee:
    payee_id: str
    name: str
    is_biller: bool


@dataclass
class Customer:
    customer_id: str
    segment: str
    open_date: pd.Timestamp
    night_owl: bool
    is_new: bool
    typical_mu: float
    beneficiaries: list[Payee] = field(default_factory=list)
    adhoc: list[Payee] = field(default_factory=list)

    @property
    def beneficiary_names(self) -> str:
        return "|".join(payee.name for payee in self.beneficiaries)

    @property
    def is_micro(self) -> bool:
        return self.segment == "micro_business"


def scale_quotas(n_customers: int, quotas: dict[str, int], n_micro: int) -> dict[str, int]:
    """Shrink episode quotas so most customers are not victims.

    When the requested quotas already fit, they are kept. Otherwise episodes are
    allocated in proportion to the requested mix, capped by the number of
    micro-business customers for CEO fraud.
    """
    budget = min(n_customers - 1, max(1, int(n_customers * 0.45)))
    items = [
        (key, int(value))
        for key, value in quotas.items()
        if int(value) > 0 and not (key == "ceo" and n_micro <= 0)
    ]
    if not items:
        return {}
    total = sum(value for _, value in items)
    if total <= budget:
        scaled = {key: (min(value, n_micro) if key == "ceo" else value) for key, value in items}
        return {key: value for key, value in scaled.items() if value > 0}

    raw = [(key, budget * value / total) for key, value in items]
    scaled = {key: int(math.floor(share)) for key, share in raw}
    remainder = budget - sum(scaled.values())
    fractional = sorted(raw, key=lambda item: -(item[1] - math.floor(item[1])))
    for index in range(remainder):
        scaled[fractional[index % len(fractional)][0]] += 1
    if "ceo" in scaled and scaled["ceo"] > n_micro:
        scaled["ceo"] = n_micro
    return {key: value for key, value in scaled.items() if value > 0}


def _person_name(rng: np.random.Generator) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def mutate_name(name: str, rng: np.random.Generator) -> str:
    """Light edit so the typed name is close to a saved beneficiary."""
    chars = list(name)
    if len(chars) < 5:
        return name + name[-1]
    index = int(rng.integers(1, len(chars) - 1))
    op = int(rng.integers(0, 3))
    if op == 0 and chars[index] != " " and chars[index + 1] != " ":
        chars[index], chars[index + 1] = chars[index + 1], chars[index]
    elif op == 1 and chars[index] != " ":
        del chars[index]
    else:
        chars.insert(index, chars[index])
    mutated = "".join(chars)
    if mutated == name:
        mutated = name[:-1] + name[-1] + name[-1]
    return mutated


def _sample_cop(rng: np.random.Generator, kind: str) -> str:
    pairs = COP_DISTRIBUTIONS[kind]
    labels = [label for label, _ in pairs]
    weights = np.array([weight for _, weight in pairs], dtype=float)
    weights = weights / weights.sum()
    return str(rng.choice(np.array(labels, dtype=object), p=weights))


def _sample_hour(rng: np.random.Generator, profile: str, night_owl: bool) -> int:
    if profile == "office":
        return int(rng.integers(9, 17))
    if profile == "evening":
        return int(rng.integers(17, 23))
    if profile == "night":
        return int(rng.choice(np.array([22, 23, 0, 1, 2, 3, 4, 5])))
    if night_owl and float(rng.random()) < 0.40:
        return int(rng.integers(0, 24))
    return int(rng.choice(np.arange(24), p=_DAYTIME_WEIGHTS))


def _timestamp(start: pd.Timestamp, day: int, hour: int, rng: np.random.Generator) -> pd.Timestamp:
    return start + pd.Timedelta(
        days=int(day),
        hours=int(hour),
        minutes=int(rng.integers(0, 60)),
        seconds=int(rng.integers(0, 60)),
    )


def _weekday(start: pd.Timestamp, day: int, n_days: int) -> int:
    if (start + pd.Timedelta(days=int(day))).weekday() < 5:
        return int(day)
    for delta in (1, -1, 2, -2, 3, -3):
        cand = day + delta
        if 0 <= cand < n_days and (start + pd.Timedelta(days=int(cand))).weekday() < 5:
            return int(cand)
    return int(day)


def _fit_offsets(offsets: list[int], n_days: int, min_start: int = 8) -> list[int]:
    span = offsets[-1]
    room = n_days - min_start - 1
    if room <= 1 or span <= room:
        return offsets
    scale = room / span
    compressed = sorted({0, *[max(0, int(round(offset * scale))) for offset in offsets]})
    return compressed


def _start_day(rng: np.random.Generator, n_days: int, span: int, min_start: int = 10) -> int:
    latest = n_days - span - 1
    earliest = min(min_start, max(0, latest))
    if latest <= earliest:
        return int(earliest)
    return int(rng.integers(earliest, latest + 1))


class _IdFactory:
    def __init__(self) -> None:
        self._personal = 1_000_000_000
        self._mule = 2_000_000_000
        self._biller = 1

    def personal(self) -> str:
        self._personal += 1
        return f"C{self._personal:010d}"

    def mule(self) -> str:
        self._mule += 1
        return f"C{self._mule:010d}"

    def biller(self) -> str:
        self._biller += 1
        return f"M{self._biller:010d}"


def _legit_amount(rng: np.random.Generator, customer: Customer, allow_spike: bool = True) -> float:
    amount = math.exp(float(rng.normal(customer.typical_mu, 0.55)))
    amount = float(np.clip(amount, 5.0, 15_000.0))
    if allow_spike and float(rng.random()) < 0.018:
        amount *= float(rng.uniform(6.0, 22.0))
        amount = min(amount, 60_000.0)
    return round(amount, 2)


def _append(
    records: list[dict],
    seq: list[int],
    *,
    customer: Customer,
    payee: Payee,
    payee_name: str,
    amount: float,
    timestamp: pd.Timestamp,
    cop: str,
    is_scam: bool,
    typology: str,
    on_list: bool,
    in_window: bool,
    drain: bool = False,
) -> None:
    seq[0] += 1
    records.append(
        {
            "seq": seq[0],
            "timestamp": timestamp,
            "customer_id": customer.customer_id,
            "payee_id": payee.payee_id,
            "payee_name": payee_name,
            "amount_gbp": round(float(amount), 2),
            "cop_result": cop,
            "is_scam": int(is_scam),
            "typology": typology if is_scam else "none",
            "account_open_date": customer.open_date,
            "is_micro_business": int(customer.is_micro),
            "is_known_biller": int(payee.is_biller),
            "on_beneficiary_list": int(on_list),
            "beneficiary_names": customer.beneficiary_names,
            "in_window": int(in_window),
            "_drain": drain,
        }
    )


def generate_dataset(
    *,
    n_customers: int = 4000,
    n_days: int = 90,
    seed: int = 42,
    quotas: dict[str, int] | None = None,
    window_start: str = WINDOW_START,
) -> pd.DataFrame:
    """Return PaySim columns and the UK FPS annotation columns together."""
    if n_customers < 20 or n_days < 14:
        raise ValueError("n_customers >= 20 and n_days >= 14 are required")

    rng = np.random.default_rng(seed)
    start = pd.Timestamp(window_start)
    ids = _IdFactory()
    seq = [0]

    billers = [
        Payee(ids.biller(), company, True) for company in COMPANIES
    ]
    customers: list[Customer] = []
    n_micro = int(round(n_customers * 0.08))
    n_new = int(round(n_customers * 0.08))
    segments = ["micro_business"] * n_micro + ["personal"] * (n_customers - n_micro)
    new_flags = [True] * n_new + [False] * (n_customers - n_new)
    rng.shuffle(segments)
    rng.shuffle(new_flags)

    for i in range(n_customers):
        segment = segments[i]
        is_new = bool(new_flags[i])
        if segment == "micro_business":
            typical_mu = float(rng.normal(6.2, 0.35))
            night_owl = float(rng.random()) < 0.02
            n_billers = 2
            n_people = int(rng.integers(2, 4))
        else:
            typical_mu = float(rng.normal(4.05, 0.30))
            night_owl = float(rng.random()) < 0.07
            n_billers = 1
            n_people = int(rng.integers(2, 5))
        age_days = int(rng.integers(5, 45)) if is_new else int(rng.integers(400, 2800))
        chosen_billers = [
            billers[int(idx)]
            for idx in rng.choice(len(billers), size=n_billers, replace=False)
        ]
        people = [
            Payee(ids.personal(), _person_name(rng), False) for _ in range(n_people)
        ]
        customers.append(
            Customer(
                customer_id=f"C{i + 1:010d}",
                segment=segment,
                open_date=start - pd.Timedelta(days=age_days),
                night_owl=night_owl,
                is_new=is_new,
                typical_mu=typical_mu,
                beneficiaries=chosen_billers + people,
            )
        )

    records: list[dict] = []
    for customer in customers:
        if customer.is_new:
            continue
        for payee in customer.beneficiaries:
            for back in (40, 18):
                amount = math.exp(customer.typical_mu) * float(rng.uniform(0.75, 1.25))
                if payee.is_biller:
                    amount *= float(rng.uniform(0.9, 1.15))
                amount = float(np.clip(amount, 8.0, 20_000.0))
                _append(
                    records,
                    seq,
                    customer=customer,
                    payee=payee,
                    payee_name=payee.name,
                    amount=amount,
                    timestamp=_timestamp(start, -back, _sample_hour(rng, "office", False), rng),
                    cop=_sample_cop(rng, "legit_known"),
                    is_scam=False,
                    typology="none",
                    on_list=True,
                    in_window=False,
                )

    # A minority of customers pay a new tradesperson in a few increasing
    # instalments. That is the legitimate cousin of an investment-scam series.
    instalment_customers = set(
        int(index)
        for index in rng.choice(len(customers), size=max(1, int(n_customers * 0.03)), replace=False)
    )
    for index in instalment_customers:
        customer = customers[index]
        payee = Payee(ids.personal(), _person_name(rng), False)
        customer.adhoc.append(payee)
        base = max(40.0, math.exp(customer.typical_mu))
        day0 = _start_day(rng, n_days, span=16, min_start=8)
        for offset, mult in ((0, 1.0), (7, 1.7), (16, 2.9)):
            if day0 + offset >= n_days:
                continue
            _append(
                records,
                seq,
                customer=customer,
                payee=payee,
                payee_name=payee.name,
                amount=round(base * mult * float(rng.uniform(0.85, 1.15)), 2),
                timestamp=_timestamp(start, day0 + offset, _sample_hour(rng, "daytime", False), rng),
                cop=_sample_cop(rng, "legit_new"),
                is_scam=False,
                typology="none",
                on_list=False,
                in_window=True,
            )

    for customer in customers:
        rate = float(rng.uniform(0.22, 0.50) if customer.is_micro else rng.uniform(0.12, 0.26))
        n_txn = int(rng.poisson(rate * n_days))
        for _ in range(n_txn):
            day = int(rng.integers(0, n_days))
            hour = _sample_hour(rng, "daytime", customer.night_owl)
            roll = float(rng.random())
            if customer.adhoc and roll < 0.18:
                payee = customer.adhoc[int(rng.integers(0, len(customer.adhoc)))]
                on_list = False
                cop_kind = "legit_new"
            elif roll < 0.50:
                # Ordinary one-off payments. A few are genuine account changes
                # or a relative whose name is close to someone already saved.
                if float(rng.random()) < 0.07:
                    base_name = customer.beneficiaries[
                        int(rng.integers(0, len(customer.beneficiaries)))
                    ].name
                    payee = Payee(ids.personal(), mutate_name(base_name, rng), False)
                else:
                    payee = Payee(ids.personal(), _person_name(rng), False)
                customer.adhoc.append(payee)
                on_list = False
                cop_kind = "legit_new"
            else:
                payee = customer.beneficiaries[int(rng.integers(0, len(customer.beneficiaries)))]
                on_list = True
                cop_kind = "legit_known"
            amount = _legit_amount(rng, customer)
            if float(rng.random()) < 0.04:
                amount = round(min(60_000.0, amount * float(rng.uniform(4.0, 16.0))), 2)
                if float(rng.random()) < 0.55:
                    payee = Payee(ids.personal(), _person_name(rng), False)
                    customer.adhoc.append(payee)
                    on_list = False
                    cop_kind = "legit_new"
            _append(
                records,
                seq,
                customer=customer,
                payee=payee,
                payee_name=payee.name,
                amount=amount,
                timestamp=_timestamp(start, day, hour, rng),
                cop=_sample_cop(rng, cop_kind),
                is_scam=False,
                typology="none",
                on_list=on_list,
                in_window=True,
            )

    quotas_used = scale_quotas(
        n_customers,
        dict(quotas or DEFAULT_SCENARIO_QUOTAS),
        n_micro=sum(customer.is_micro for customer in customers),
    )
    micro_indexes = [i for i, customer in enumerate(customers) if customer.is_micro]
    other_indexes = [i for i, customer in enumerate(customers) if not customer.is_micro]
    rng.shuffle(micro_indexes)
    rng.shuffle(other_indexes)
    assignments: list[tuple[int, str]] = []
    ceo_n = quotas_used.get("ceo", 0)
    for index in micro_indexes[:ceo_n]:
        assignments.append((index, "ceo"))
    used = {index for index, _ in assignments}
    pool = [index for index in micro_indexes[ceo_n:] + other_indexes if index not in used]
    rest: list[str] = []
    for typology in TYPICAL_TYPOLOGIES:
        if typology == "ceo":
            continue
        rest.extend([typology] * quotas_used.get(typology, 0))
    rng.shuffle(rest)
    if len(rest) > len(pool):
        rest = rest[: len(pool)]
    for index, typology in zip(pool, rest, strict=False):
        assignments.append((index, typology))

    def dedicated(name: str | None = None) -> Payee:
        return Payee(ids.mule(), name or _person_name(rng), False)

    for index, typology in assignments:
        customer = customers[index]
        if typology == "purchase":
            # Most purchase scams are ordinary-looking transfers to a new account.
            payee = dedicated()
            amount = _legit_amount(rng, customer, allow_spike=False)
            if float(rng.random()) < 0.25:
                amount = round(min(2_500.0, amount * float(rng.uniform(1.8, 4.0))), 2)
            day = _start_day(rng, n_days, span=0)
            _append(
                records, seq, customer=customer, payee=payee, payee_name=payee.name,
                amount=amount,
                timestamp=_timestamp(start, day, _sample_hour(rng, "daytime", customer.night_owl), rng),
                cop=_sample_cop(rng, typology), is_scam=True, typology=typology,
                on_list=False, in_window=True,
            )
        elif typology == "advance_fee":
            payee = dedicated()
            amount = _legit_amount(rng, customer, allow_spike=False)
            if float(rng.random()) < 0.45:
                amount = round(min(4_000.0, max(80.0, amount * float(rng.uniform(2.0, 6.0)))), 2)
            day = _start_day(rng, n_days, span=0)
            _append(
                records, seq, customer=customer, payee=payee, payee_name=payee.name,
                amount=amount,
                timestamp=_timestamp(start, day, _sample_hour(rng, "daytime", customer.night_owl), rng),
                cop=_sample_cop(rng, typology), is_scam=True, typology=typology,
                on_list=False, in_window=True,
            )
        elif typology == "investment":
            payee = dedicated()
            offsets = _fit_offsets([0, 5, 11, 18], n_days)
            base = max(30.0, math.exp(customer.typical_mu) * float(rng.uniform(0.8, 1.6)))
            mults = [1.0, 1.6, 2.8, 5.0]
            day0 = _start_day(rng, n_days, span=offsets[-1])
            for step, (offset, mult) in enumerate(zip(offsets, mults[: len(offsets)], strict=False)):
                saved = step > 0 and float(rng.random()) < 0.45
                _append(
                    records, seq, customer=customer, payee=payee, payee_name=payee.name,
                    amount=float(np.clip(base * mult * float(rng.uniform(0.85, 1.2)), 20, 25_000)),
                    timestamp=_timestamp(start, day0 + offset, _sample_hour(rng, "daytime", False), rng),
                    cop=_sample_cop(rng, typology), is_scam=True, typology=typology,
                    on_list=saved, in_window=True,
                )
        elif typology == "romance":
            payee = dedicated()
            offsets = _fit_offsets([0, 8, 18, 32], n_days)
            base = max(20.0, math.exp(customer.typical_mu) * float(rng.uniform(0.6, 1.3)))
            mults = [1.0, 1.5, 2.6, 4.5]
            day0 = _start_day(rng, n_days, span=offsets[-1])
            for step, (offset, mult) in enumerate(zip(offsets, mults[: len(offsets)], strict=False)):
                profile = "evening" if float(rng.random()) < 0.45 else "daytime"
                saved = step > 0 and float(rng.random()) < 0.40
                _append(
                    records, seq, customer=customer, payee=payee, payee_name=payee.name,
                    amount=float(np.clip(base * mult * float(rng.uniform(0.85, 1.2)), 15, 12_000)),
                    timestamp=_timestamp(start, day0 + offset, _sample_hour(rng, profile, False), rng),
                    cop=_sample_cop(rng, typology), is_scam=True, typology=typology,
                    on_list=saved, in_window=True,
                )
        elif typology in {"impersonation_police_bank", "impersonation_other"}:
            payee = dedicated()
            quiet = float(rng.random()) < 0.40
            if quiet:
                amount = _legit_amount(rng, customer, allow_spike=False) * float(rng.uniform(1.4, 3.5))
                profile = "daytime"
                drain = False
            elif typology == "impersonation_police_bank":
                amount = float(np.clip(math.exp(float(rng.normal(8.0, 0.55))), 500, 40_000))
                profile = "night" if float(rng.random()) < 0.45 else "evening"
                drain = float(rng.random()) < 0.30
            else:
                amount = float(np.clip(math.exp(float(rng.normal(7.2, 0.55))), 200, 15_000))
                profile = "daytime"
                drain = False
            day = _start_day(rng, n_days, span=0)
            hour = _sample_hour(rng, profile, False)
            _append(
                records, seq, customer=customer, payee=payee, payee_name=payee.name,
                amount=round(float(amount), 2),
                timestamp=_timestamp(start, day, hour, rng),
                cop=_sample_cop(rng, "legit_new" if quiet else typology),
                is_scam=True, typology=typology,
                on_list=False, in_window=True, drain=drain,
            )
        elif typology == "invoice_mandate":
            base_name = customer.beneficiaries[int(rng.integers(0, len(customer.beneficiaries)))].name
            lookalike = float(rng.random()) < 0.55
            payee = dedicated(mutate_name(base_name, rng) if lookalike else _person_name(rng))
            typical = math.exp(customer.typical_mu)
            amount = typical * float(rng.uniform(0.8, 1.8))
            if customer.is_micro:
                amount *= float(rng.uniform(1.4, 4.0))
            amount = float(np.clip(amount, 30, 20_000))
            day = _weekday(start, _start_day(rng, n_days, span=0), n_days)
            _append(
                records, seq, customer=customer, payee=payee, payee_name=payee.name,
                amount=amount,
                timestamp=_timestamp(start, day, _sample_hour(rng, "office", False), rng),
                cop=_sample_cop(rng, typology if lookalike else "legit_new"),
                is_scam=True, typology=typology,
                on_list=False, in_window=True,
            )
        elif typology == "ceo":
            payee = dedicated(f"{rng.choice(COMPANIES)} Settlement")
            if float(rng.random()) < 0.30:
                amount = math.exp(customer.typical_mu) * float(rng.uniform(2.0, 5.0))
                drain = False
            else:
                amount = float(rng.uniform(6_000, 42_000))
                drain = float(rng.random()) < 0.25
            day = _weekday(start, _start_day(rng, n_days, span=0), n_days)
            _append(
                records, seq, customer=customer, payee=payee, payee_name=payee.name,
                amount=round(float(amount), 2),
                timestamp=_timestamp(start, day, _sample_hour(rng, "office", False), rng),
                cop=_sample_cop(rng, typology), is_scam=True, typology=typology,
                on_list=False, in_window=True, drain=drain,
            )

    _apply_balances(records, rng)
    _apply_dest_balances(records, rng)
    _attach_paysim_and_ids(records, start)
    frame = pd.DataFrame.from_records(records)
    frame = frame.sort_values(["timestamp", "seq"]).reset_index(drop=True)
    frame["txn_id"] = [f"T{i:08d}" for i in range(1, len(frame) + 1)]
    frame["currency"] = "GBP"
    frame.attrs["scenario_quotas"] = quotas_used
    frame.attrs["n_customers"] = n_customers
    frame.attrs["n_days"] = n_days
    frame.attrs["seed"] = seed
    return frame


def _apply_balances(records: list[dict], rng: np.random.Generator) -> None:
    ordered = sorted(records, key=lambda row: (row["customer_id"], row["timestamp"], row["seq"]))
    balance: dict[str, float] = {}
    for row in ordered:
        customer_id = row["customer_id"]
        if customer_id not in balance:
            if row["is_micro_business"]:
                balance[customer_id] = float(rng.uniform(5_000, 40_000))
            else:
                balance[customer_id] = float(rng.uniform(400, 6_000))
        bal = balance[customer_id]
        amount = float(row["amount_gbp"])
        if row.pop("_drain", False):
            bal = amount * float(rng.uniform(1.0, 1.18))
        elif bal < amount:
            bal = amount * float(rng.uniform(1.4, 3.5))
        row["balance_before_gbp"] = round(bal, 2)
        balance[customer_id] = bal - amount


def _apply_dest_balances(records: list[dict], rng: np.random.Generator) -> None:
    ordered = sorted(records, key=lambda row: (row["timestamp"], row["seq"]))
    balance: dict[str, float] = {}
    for row in ordered:
        payee_id = row["payee_id"]
        if payee_id not in balance:
            balance[payee_id] = float(rng.uniform(0, 2_000))
        old = balance[payee_id]
        row["oldbalanceDest"] = round(old, 2)
        balance[payee_id] = old + float(row["amount_gbp"])
        row["newbalanceDest"] = round(balance[payee_id], 2)


def _attach_paysim_and_ids(records: list[dict], start: pd.Timestamp) -> None:
    origin = start - pd.Timedelta(days=60)
    for row in records:
        delta_hours = (row["timestamp"] - origin) / pd.Timedelta(hours=1)
        row["step"] = int(math.floor(float(delta_hours))) + 1
        row["type"] = "TRANSFER" if row["amount_gbp"] >= 1000 else "PAYMENT"
        row["amount"] = row["amount_gbp"]
        row["nameOrig"] = row["customer_id"]
        row["nameDest"] = row["payee_id"]
        row["oldbalanceOrg"] = row["balance_before_gbp"]
        row["newbalanceOrig"] = round(row["balance_before_gbp"] - row["amount_gbp"], 2)
        row["isFraud"] = row["is_scam"]
        row["isFlaggedFraud"] = int(row["amount_gbp"] > 200_000)
        sort_code, account = sort_code_and_account(row["payee_id"])
        row["payee_sort_code"] = sort_code
        row["payee_account_number"] = account

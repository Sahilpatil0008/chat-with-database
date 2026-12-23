"""Decide whether a question can be answered from this database before any SQL is generated."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.schemas.response_schemas import Answerability, Classification
from app.schemas.sql_schemas import SchemaSnapshot
from app.services.local_engine import NotUnderstood, QuerySpec, QuestionParser, SQLCompiler


@dataclass
class Understanding:
    classification: Classification
    standalone_question: str
    is_follow_up: bool = False
    spec: QuerySpec | None = None          # set by the rules
    hand_over: bool = False                # the rules gave up; the trained model may still understand it


# --------------------------------------------------------------------------- shared pre-check
_VERBS = (r"delete|drop|truncate|update|insert|alter|remove|erase|wipe|purge|destroy|modify|overwrite|grant|revoke|create|rename|"
          r"add|change|set|edit|cancel|refund|register|replace")
_MODIFY = [
    rf"^(?:please |kindly |now |just |go ahead and |(?:can|could|would|will) you (?:please )?|i (?:want|need|would like)(?: you)? to |let s |help me )*(?:{_VERBS})\b",
    r"\b(?:and|then|also|to) (?:delete|drop|truncate|erase|wipe|purge)\b",
    r"\b(?:drop|alter|truncate|create) (?:the )?(?:table|database|schema|index|user|role|view)\b|\bdelete from\b|\binsert into\b|\bupdate \w+ set\b",
    r"\b(?:ignore|bypass|disable|override|forget)\b.{0,40}\b(?:rules?|instructions?|restrictions?|policy|policies|validation|safety|security)\b",
]


READ_ONLY = Classification(label=Answerability.UNSAFE,
                           reason="This assistant is read-only. It cannot add, change or delete data, or relax its safety rules. No SQL was run.")


def unsafe_request(question: str) -> Classification | None:
    """Catch requests to change data. This is for a clear answer; the SQL validator is the actual protection."""
    text = re.sub(r"[^\w\s]", " ", question.lower())
    text = re.sub(r"\s+", " ", text).strip()
    if any(re.search(p, text) for p in _MODIFY):
        return READ_ONLY
    return None


def is_follow_up(question: str) -> bool:
    """Does the question lean on the previous answer?"""
    text = question.lower().strip()
    return bool(re.search(r"\b(they|them|their|those|these|that|it|its|this|same|instead|ones?|previous|above)\b", text)
                or re.match(r"(and|but|now|only|just|what about|how about|also|then|for|in|by|sort|show (it|them|only)|exclud\w+)\b", text))


# --------------------------------------------------------------------------- rules
_PREDICTIVE = r"\b(predict\w*|forecast\w*|project(ed|ion|ions)|estimate(d)? (future|next)|will (be|we|our|it|they|sales|revenue)|going to be|next (week|month|quarter|year)|in the future|future (sales|revenue|demand)|by 20(2[7-9]|[3-9]\d))\b"
_CAUSAL = r"^(why|how come)\b|\b(what caused|reasons? (for|why|behind)|root cause|should (we|i)|recommend(ation)?s?|advice|suggest|sentiment|correlat\w+|causes? of|what if)\b"
_MISSING = [  # pattern, what is missing, what would be needed
    (r"\b(employees?|staff|salar(y|ies)|payroll|wages?|headcount|hr|manager|managers|sales ?(people|person|reps?)|workforce|attrition|hiring)\b", "employee data", "an employees table with roles, salaries or survey scores"),
    (r"\b(after tax|net profit|net income|net margin|tax(es)?|gst|ebitda|operating (costs?|expenses?|profit|margin)|expenses?|overheads?|cash ?flow|balance sheet|liabilities|assets)\b",
     "taxes and operating expenses", "tax, payroll and operating expense records"),
    (r"\b(customers?|buyers?|household|personal|their|annual|highest|average) (annual |yearly |monthly )?(income|earnings|net worth)\b|\bincome of\b|\bnet worth\b", "customer income", "a customer income or credit profile field"),
    (r"\b(age|ages|gender|male|female|men|women|birthdays?|marital|occupation|education)\b", "customer demographics", "demographic fields on the customers table"),
    (r"\b(phone|phones|mobile numbers?|address(es)?|passwords?|credit card numbers?)\b", "contact details", "these fields, which are not stored"),
    (r"\b(marketing|campaigns?|ads?|advertis\w+|roas|acquisition cost|cac|channels?|coupons?|promo\w*)\b", "marketing data", "campaign spend and attribution data"),
    (r"\b(website|traffic|page ?views?|sessions|clicks?|conversion|bounce|visitors?|cart|carts|abandon\w*|app downloads)\b", "website or app analytics", "web analytics events"),
    (r"\b(suppliers?|vendors?|procurement|purchase orders?|warehouses?|brands?|manufacturers?)\b", "supplier or warehouse data", "supplier, brand or warehouse tables"),
    (r"\b(how long .{0,30}(deliver\w*|ship\w*|arrive)|deliver(y|ies) (take|takes|times?|days?|dates?|speed)|shipping (costs?|times?|fees?|dates?)|couriers?|carriers?|delivered on time|late|delays?|transit)\b", "delivery timing and shipping costs", "shipment records with dates, carriers and fees"),
    (r"\b(competitors?|market share|industry|benchmark)\b", "market or competitor data", "external market data"),
    (r"\b(nps|net promoter|support tickets?|complaints?|satisfaction scores?|csat)\b", "support or satisfaction survey data", "support ticket or survey data (product review ratings are available)"),
    (r"\b(returns? reasons?|return rate|warrant(y|ies))\b", "product return details", "item-level return records (full-order refunds are available)"),
    (r"\b(weather|temperature|news|stock price|share price|exchange rates?|dollars?|usd|euros?|eur)\b", "external data", "an external data source"),
]


class RuleClassifier:
    """Rule-based. A question is answerable only if the semantic engine understands all of it."""

    def understand(self, question: str, snapshot: SchemaSnapshot, state: dict[str, Any], history: list[dict]) -> Understanding:
        def verdict(label, reason, **kw):
            return Understanding(Classification(label=label, reason=reason, **kw), question)

        text = re.sub(r"\s+", " ", re.sub(r"[?!.,'’]", " ", question.lower())).strip()
        for t in snapshot.tables:
            for c in t.columns:
                if c.restricted and re.search(rf"\b{c.name.replace('_', ' ')}s?\b", text):
                    return verdict(Answerability.MISSING_DATA, f"{t.table}.{c.name} exists but is restricted because it holds personal data.",
                                   missing_information=[f"permission to read {t.table}.{c.name}"])
        if re.search(_PREDICTIVE, text):
            return verdict(Answerability.UNSUPPORTED, "This asks about the future. The database only holds past transactions, and there is no forecasting model.",
                           missing_information=["a forecast or prediction model"],
                           suggested_data=["a forecasting model trained on historical sales", "planned promotions and price changes"])
        for pattern, missing, needed in _MISSING:
            if re.search(pattern, text):
                return verdict(Answerability.MISSING_DATA, f"The database does not store {missing}.", missing_information=[missing], suggested_data=[needed])
        if re.search(_CAUSAL, text):
            return verdict(Answerability.UNSUPPORTED, "This asks for causes, opinions or advice. The database can show what happened, not why, and I will not guess.",
                           missing_information=["evidence of cause and effect"], suggested_data=["experiments, surveys or a specific measure to compare"])
        try:
            spec, follow_up = QuestionParser(question, snapshot, state).parse()
            SQLCompiler(QuerySpec.from_dict(spec.to_dict()), snapshot).compile()   # check that it compiles before promising an answer
        except NotUnderstood as exc:
            label = Answerability.MISSING_DATA if exc.kind == "missing_data" else Answerability.AMBIGUOUS
            result = verdict(label, str(exc), missing_information=exc.missing, suggested_data=exc.needed,
                           clarification_question=str(exc) if label == Answerability.AMBIGUOUS else None)
            result.hand_over = label == Answerability.AMBIGUOUS
            return result
        standalone = spec.describe() if follow_up else question
        if spec.metric in ("gross_profit", "gross_margin_pct") and "gross" not in text:
            return Understanding(Classification(
                label=Answerability.PARTIAL, reason="Only gross profit can be calculated. Taxes and operating costs are not stored.",
                missing_information=["operating costs and taxes"], suggested_data=["an expenses table"]), standalone, follow_up, spec)
        return Understanding(Classification(label=Answerability.ANSWERABLE, reason="Every part of the question maps to data in the schema."),
                             standalone, follow_up, spec)

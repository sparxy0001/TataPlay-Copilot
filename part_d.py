"""Part D (Tasks 1-4): LLM Client Demos, Classification, Extraction, and Policy RAG.

Executes all required mock_llm demonstrations, weak/zero-shot/few-shot
LangChain classification, Pydantic TicketRecord extraction with validation retries,
and ChromaDB policy retrieval evaluation, calibration, and chunk-size experiments.
"""

import json
import os
import re
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import llm_client
import mock_llm
from rag import PolicyStore

RAW_DIR = os.path.join("data", "raw")
POLICIES_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"
VALID_LABELS = ["billing", "signal", "plan_change", "cancellation"]
FALLBACK_ANSWER = "I don't have enough information to answer that."


class TicketRecord(BaseModel):
    """Structured ticket extraction schema validated by Pydantic v2."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def lc_call_llm(prompt_value) -> str:
    """Adapter for LangChain ChatPromptValue -> llm_client.call_llm()."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [
        {"role": role_map.get(m.type, m.type), "content": m.content}
        for m in prompt_value.to_messages()
    ]
    return llm_client.call_llm(messages)


def task1_demos() -> None:
    """Run Task 1(a)-(d) client reliability demonstrations."""
    print("=== TASK 1: CLIENT RELIABILITY DEMONSTRATIONS ===")

    # (a) 401 and 404 without retrying
    mock_llm.reset()
    llm_client.reset_stats()
    try:
        llm_client.call_llm([{"role": "user", "content": "hello"}], headers={})
    except RuntimeError as exc:
        print(f"(a) No Auth header raised cleanly (retries={llm_client.STATS['retries_429']}): {exc}")

    mock_llm.reset()
    llm_client.reset_stats()
    try:
        llm_client.call_llm(
            [{"role": "user", "content": "hello"}],
            url="https://openrouter.ai/api/v1/wrong_endpoint",
        )
    except RuntimeError as exc:
        print(f"(a) Wrong URL raised cleanly (retries={llm_client.STATS['retries_429']}): {exc}")

    # (b) finish_reason == "length" when max_tokens=3
    mock_llm.reset()
    llm_client.reset_stats()
    trunc = llm_client.call_llm([{"role": "user", "content": "Tell me what you can do."}], max_tokens=3)
    print(f"(b) max_tokens=3 -> finish_reason={llm_client.STATS['last_finish_reason']!r}, text={trunc!r}")

    # (c) Statelessness / memory
    mock_llm.reset()
    llm_client.reset_stats()
    ans_alone = llm_client.call_llm([{"role": "user", "content": "What is my name?"}])
    ans_with_history = llm_client.call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"(c) Alone: {ans_alone!r}")
    print(f"(c) With history: {ans_with_history!r}")

    # (d) 30 simple calls triggering 3 rate limits -> 33 total calls
    mock_llm.reset()
    llm_client.reset_stats()
    for i in range(30):
        _ = llm_client.call_llm([{"role": "user", "content": f"Ping {i}"}])
    print(
        f"(d) 30 calls completed: total_post_calls={llm_client.STATS['total_calls']}, "
        f"retries_429={llm_client.STATS['retries_429']}"
    )
    assert llm_client.STATS["total_calls"] == 33 and llm_client.STATS["retries_429"] == 3


def task2_classification() -> None:
    """Run Task 2 weak, zero-shot, and few-shot ticket classification."""
    print("\n=== TASK 2: PROMPT DESIGN & FEW-SHOT CLASSIFICATION ===")
    tickets_df = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    readable = tickets_df.loc[tickets_df["text"].str.strip() != "..."].copy().reset_index(drop=True)
    examples_df = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))
    print(f"Readable tickets: {len(readable)} (dropped {len(tickets_df) - len(readable)})")

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    zero_sys = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage assistant. "
        "Classify the customer support ticket into exactly one of these four allowed labels: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label and do not create or invent any new labels."
    )
    examples_block = "\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}" for _, row in examples_df.iterrows()
    )
    few_sys = f"{zero_sys}\n\nExamples:\n{examples_block}"

    runs = {}
    for mode, sys_prompt in [("weak", weak_sys), ("zero_shot", zero_sys), ("few_shot", few_sys)]:
        mock_llm.reset()
        llm_client.reset_stats()
        prompt = ChatPromptTemplate.from_messages([
            ("system", "{sys_msg}"),
            ("human", "{ticket_text}"),
        ]).partial(sys_msg=sys_prompt)
        chain = prompt | lc_call_llm | StrOutputParser()

        preds = [chain.invoke({"ticket_text": t}).strip() for t in readable["text"]]
        valid_mask = [p in VALID_LABELS for p in preds]
        n_valid = sum(valid_mask)
        n_correct = sum(p == true for p, true in zip(preds, readable["true_category"]))
        acc = 100.0 * n_correct / len(readable)
        runs[mode] = preds
        print(
            f"  {mode:10s} | valid={n_valid}/{len(readable)} | "
            f"correct={n_correct}/{len(readable)} ({acc:.2f}%) | "
            f"retries_429={llm_client.STATS['retries_429']} | total_calls={llm_client.STATS['total_calls']}"
        )

    out_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": runs["zero_shot"],
        "few_shot": runs["few_shot"],
    })
    out_path = os.path.join(OUT_DIR, "ticket_classification.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out_df)} rows).")

    wrong = readable.loc[out_df["few_shot"] != out_df["true_category"]].copy()
    wrong["few_shot"] = out_df.loc[wrong.index, "few_shot"]
    print(f"\nTickets few-shot got wrong ({len(wrong)}):")
    for _, r in wrong.iterrows():
        print(f"  {r['ticket_id']} | true={r['true_category']} | pred={r['few_shot']} | text={r['text']}")


def task3_extraction() -> None:
    """Run Task 3 Pydantic validation demo and 150-ticket extraction pipeline."""
    print("\n=== TASK 3: VALIDATED STRUCTURED EXTRACTION ===")
    # Hand-made Pydantic demos
    rec_coerced = TicketRecord(subscriber_id=None, category="billing", urgency="3", wants_refund=False)
    print(f"Demo 1 (urgency='3'): coerced urgency={rec_coerced.urgency!r} (type={type(rec_coerced.urgency).__name__})")

    for label, kwargs in [
        ("Demo 2 (urgency=9)", {"subscriber_id": None, "category": "billing", "urgency": 9, "wants_refund": False}),
        ("Demo 3 (category='refund')", {"subscriber_id": None, "category": "refund", "urgency": 2, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**kwargs)
        except ValidationError as exc:
            err = exc.errors()[0]
            print(f"{label}: ValidationError field={err['loc']} type={err['type']} msg={err['msg']}")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract structured ticket fields as JSON.\n{format_instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    last_raw = {"text": ""}

    def capture_call_llm(prompt_value) -> str:
        """Invoke llm_client via LangChain prompt value and retain raw text for retries."""
        reply = lc_call_llm(prompt_value)
        last_raw["text"] = reply
        return reply

    chain = prompt | capture_call_llm | parser

    tickets_df = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    mock_llm.reset()
    llm_client.reset_stats()

    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    records_out = []
    first_pass_ok = 0
    retry_ok = 0
    manual_review = 0
    fail_not_json_prose = 0
    fail_not_json_unreadable = 0
    fail_schema_urgency = 0
    fail_schema_category = 0
    fail_schema_other = 0

    for _, row in tickets_df.iterrows():
        tid = row["ticket_id"]
        text = row["text"]
        prompt_val = prompt.invoke({"ticket_text": text})
        conv_msgs = [
            {"role": role_map.get(m.type, m.type), "content": m.content}
            for m in prompt_val.to_messages()
        ]

        parsed_rec = None
        attempts = 0
        for attempt in range(3):  # 1 initial chain invoke + up to 2 retries
            attempts = attempt + 1
            try:
                if attempts == 1:
                    parsed_rec = chain.invoke({"ticket_text": text})
                else:
                    last_raw["text"] = llm_client.call_llm(conv_msgs)
                    parsed_rec = parser.parse(last_raw["text"])
                if attempts == 1:
                    first_pass_ok += 1
                else:
                    retry_ok += 1
                break
            except (OutputParserException, ValidationError) as exc:
                raw_reply = last_raw["text"]
                if attempts == 1:
                    # Classify first-attempt failure kind
                    try:
                        obj = json.loads(raw_reply)
                        if isinstance(obj, dict):
                            if obj.get("urgency") == 7:
                                fail_schema_urgency += 1
                            elif obj.get("category") not in ("billing", "signal", "plan_change", "cancellation", "other"):
                                fail_schema_category += 1
                            else:
                                fail_schema_other += 1
                        else:
                            fail_not_json_prose += 1
                    except Exception:
                        if str(text).strip() in ("", "..."):
                            fail_not_json_unreadable += 1
                        else:
                            fail_not_json_prose += 1

                conv_msgs.append({"role": "assistant", "content": raw_reply})
                conv_msgs.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

        if parsed_rec is None:
            manual_review += 1
            records_out.append({
                "ticket_id": tid,
                "status": "manual_review",
                "attempts": attempts,
                "record": None,
            })
        else:
            records_out.append({
                "ticket_id": tid,
                "status": "valid",
                "attempts": attempts,
                "record": json.loads(parsed_rec.model_dump_json()),
            })

    out_path = os.path.join(OUT_DIR, "ticket_extractions.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for item in records_out:
            f.write(json.dumps(item) + "\n")

    valid_records = [r["record"] for r in records_out if r["status"] == "valid"]
    n_refund = sum(1 for r in valid_records if r["wants_refund"] is True)
    n_null_sid = sum(1 for r in valid_records if r["subscriber_id"] is None)

    print(f"Total tickets: {len(records_out)}")
    print(f"  Valid on 1st attempt: {first_pass_ok}")
    print(f"  Valid after retry:    {retry_ok}")
    print(f"  Manual review:        {manual_review}")
    print(
        f"First-attempt failures ({fail_not_json_prose + fail_not_json_unreadable + fail_schema_urgency + fail_schema_category + fail_schema_other}): "
        f"non-JSON prose={fail_not_json_prose}, unreadable={fail_not_json_unreadable}, "
        f"schema urgency=7 -> {fail_schema_urgency}, schema bad category -> {fail_schema_category}, other={fail_schema_other}"
    )
    print(f"Rate-limited calls recovered: {llm_client.STATS['retries_429']} (total_calls={llm_client.STATS['total_calls']})")
    print(f"Among {len(valid_records)} valid records: wants_refund=True -> {n_refund}, subscriber_id=null -> {n_null_sid}")
    print(f"Wrote {out_path}.")


def keyword_baseline_predict(question: str, policy_words: dict[str, set[str]]) -> str:
    """Predict best matching policy file using STOP-filtered word overlap."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file = min(
        sorted(policy_words.keys()),
        key=lambda fn: (-len(q_words & policy_words[fn]), fn),
    )
    return best_file


def answer_policy(question: str, store: PolicyStore, threshold: float, grounded: bool = True) -> tuple[str, list[str], list[dict]]:
    """Answer a policy question using RAG (grounded with threshold) or ungrounded."""
    hits = store.retrieve(question, k=3)
    if grounded:
        if hits[0]["similarity"] < threshold:
            return FALLBACK_ANSWER, [], hits
        sys_msg = (
            "POLICY ASSISTANT. Answer the subscriber's question using ONLY the context below. "
            "If the context does not contain enough information to answer, say: "
            "I don't have enough information to answer that."
        )
        ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        user_msg = f"CONTEXT:\n{ctx_block}\nQUESTION:\n{question}"
        reply = llm_client.call_llm([
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ])
        sources = [h["source"] for h in hits]
        return reply, sources, hits
    else:
        reply = llm_client.call_llm([
            {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
            {"role": "user", "content": question},
        ])
        return reply, [], hits


def task4_rag() -> None:
    """Run Task 4 chunking, ChromaDB retrieval, threshold calibration, and chunk-size experiment."""
    print("\n=== TASK 4: RETRIEVAL-AUGMENTED POLICY ASSISTANT ===")
    store_400 = PolicyStore(POLICIES_DIR, chunk_size=400, overlap=60, collection_name="policies_400")
    print(f"Chunk counts (400/60): total={store_400.total_chunks}, per_file={store_400.chunk_counts}")

    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv")).fillna("")
    policy_words = {}
    for fn in sorted(os.listdir(POLICIES_DIR)):
        if fn.endswith(".txt"):
            with open(os.path.join(POLICIES_DIR, fn), "r", encoding="utf-8") as f:
                policy_words[fn] = set(re.findall(r"[a-z]+", f.read().lower())) - mock_llm.STOP

    ans_sims, unans_sims = [], []
    top3_hits, top1_hits, kw_hits = 0, 0, 0
    retrieval_rows = []
    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_f = row["expected_file"]
        exp_fact = row["expected_fact"]
        hits = store_400.retrieve(q, k=3)
        top1_src = hits[0]["source"]
        top1_sim = hits[0]["similarity"]
        hit3 = exp_f in [h["source"] for h in hits] if exp_f else False
        hit1 = (top1_src == exp_f) if exp_f else False
        if exp_f:
            ans_sims.append(top1_sim)
            if hit3:
                top3_hits += 1
            if hit1:
                top1_hits += 1
            if keyword_baseline_predict(q, policy_words) == exp_f:
                kw_hits += 1
        else:
            unans_sims.append(top1_sim)
        retrieval_rows.append((q, exp_f, exp_fact, top1_src, top1_sim, hit3, hits))

    print(f"Answerable (12): top-3 hits={top3_hits}/12, top-1 hits={top1_hits}/12, keyword baseline={kw_hits}/12")
    print(f"Answerable top-1 similarity: min={min(ans_sims):.4f}, max={max(ans_sims):.4f}, mean={sum(ans_sims)/len(ans_sims):.4f}")
    print(f"Unanswerable top-1 similarities: {[round(s, 4) for s in unans_sims]}")

    threshold = round((min(ans_sims) + max(unans_sims)) / 2.0, 4)
    margin = min(ans_sims) - max(unans_sims)
    print(f"Calibrated rejection threshold: {threshold:.4f} (margin={margin:.4f})")

    # Grounded and ungrounded runs
    mock_llm.reset()
    llm_client.reset_stats()
    rag_eval_records = []
    grounded_fact_ok = 0
    unans_fallback_ok = 0
    for q, exp_f, exp_fact, top1_src, top1_sim, hit3, _ in retrieval_rows:
        g_ans, _, _ = answer_policy(q, store_400, threshold=threshold, grounded=True)
        if exp_f:
            if exp_fact.lower() in g_ans.lower():
                grounded_fact_ok += 1
        else:
            if g_ans == FALLBACK_ANSWER:
                unans_fallback_ok += 1
        rag_eval_records.append({
            "question": q,
            "expected_file": exp_f,
            "top1_source": top1_src,
            "top1_similarity": round(top1_sim, 4),
            "hit_at_3": hit3,
            "grounded_answer": g_ans,
            "ungrounded_answer": "",
            "_expected_fact": exp_fact,
        })

    mock_llm.reset()
    llm_client.reset_stats()
    for rec in rag_eval_records:
        u_ans, _, _ = answer_policy(rec["question"], store_400, threshold=threshold, grounded=False)
        rec["ungrounded_answer"] = u_ans

    rag_df = pd.DataFrame(rag_eval_records).drop(columns=["_expected_fact"])
    rag_path = os.path.join(OUT_DIR, "rag_eval.csv")
    rag_df.to_csv(rag_path, index=False)
    print(f"Grounded (400/60): expected fact in {grounded_fact_ok}/12 answerable; fallback in {unans_fallback_ok}/4 unanswerable")
    print(f"Ungrounded unique answers count: {rag_df['ungrounded_answer'].nunique()} -> {rag_df['ungrounded_answer'].iloc[0]!r}")
    print(f"Wrote {rag_path} ({len(rag_df)} rows).")

    # Task 4(e): Chunk size 200 / overlap 30
    store_200 = PolicyStore(POLICIES_DIR, chunk_size=200, overlap=30, collection_name="policies_200")
    print(f"\nChunk counts (200/30): total={store_200.total_chunks}, per_file={store_200.chunk_counts}")

    ans_200_sims, unans_200_sims = [], []
    for _, row in eval_df.iterrows():
        s1 = store_200.retrieve(row["question"], k=3)[0]["similarity"]
        if row["expected_file"]:
            ans_200_sims.append(s1)
        else:
            unans_200_sims.append(s1)
    thr_200 = round((min(ans_200_sims) + max(unans_200_sims)) / 2.0, 4)

    mock_llm.reset()
    llm_client.reset_stats()
    in_top3_200, ans_ok_200 = 0, 0
    for _, row in eval_df.iterrows():
        if not row["expected_file"]:
            continue
        q = row["question"]
        exp_fact = row["expected_fact"]
        g_ans, _, hits = answer_policy(q, store_200, threshold=min(threshold, thr_200), grounded=True)
        joined_chunks = " ".join(h["text"] for h in hits)
        if exp_fact.lower() in joined_chunks.lower():
            in_top3_200 += 1
        if exp_fact.lower() in g_ans.lower():
            ans_ok_200 += 1
    print(f"Chunk 200/30 (12 answerable): fact in top-3 chunks={in_top3_200}/12, grounded answer has fact={ans_ok_200}/12")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    task1_demos()
    task2_classification()
    task3_extraction()
    task4_rag()


if __name__ == "__main__":
    main()

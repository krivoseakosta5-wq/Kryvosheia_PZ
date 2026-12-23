"""Lesson 4.2's complete support-ticket-triage comparison: the same 9 held-out
test tickets routed first through a classical TF-IDF + LogisticRegression
classifier trained on 30 labeled tickets, then through the exact same
unmodified Phi-4-mini-instruct used in lesson 4.1, asked zero-shot (no
training examples at all). Reproduces this lesson's own 77.8%-vs-100% numbers.

Run from this lesson's folder (after `pip install -r ../requirements.txt`):
    python assets/ticket_triage.py

Before running: set MY_VARIANT below to your assigned number (1-4), per the
README's "Practical tasks" section 9 -- the four prompt options are listed
there and in PROMPT_VARIANTS below, worded identically in both places.
"""
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from llama_cpp import Llama

# --- Training data: 30 hand-labeled tickets, 10 per category ---------------
TRAIN = [
    ("I was charged twice for my monthly subscription, please refund one of the charges.", "billing"),
    ("My credit card was billed $49.99 but my plan should only cost $29.99.", "billing"),
    ("If I downgrade my plan, will I lose access to any premium features?", "billing"),
    ("I want to cancel my subscription and get a refund for the remaining days this month.", "billing"),
    ("The autopay charge on my account doesn't match the price I agreed to at signup.", "billing"),
    ("Why was my payment declined even though my card has sufficient funds?", "billing"),
    ("I need a receipt for my last three invoices for expense reporting.", "billing"),
    ("My plan renewed automatically and I was charged before I could cancel it.", "billing"),
    ("There's a duplicate charge on my statement from this billing cycle.", "billing"),
    ("I'd like to switch to the annual plan to save on the monthly subscription cost.", "billing"),

    ("The app crashes every time I try to upload a photo.", "technical"),
    ("I'm getting a 500 error when I open the dashboard page.", "technical"),
    ("The search bar on the homepage is completely broken.", "technical"),
    ("The mobile app won't load past the splash screen.", "technical"),
    ("I can't log in because the login page keeps throwing an error.", "technical"),
    ("The checkout page freezes when I click the submit button.", "technical"),
    ("Your website is extremely slow and times out on every page.", "technical"),
    ("The export button on the reports page does nothing when clicked.", "technical"),
    ("I keep getting a blank white screen instead of the settings page.", "technical"),
    ("The notifications page shows a loading spinner forever and never loads.", "technical"),

    ("I forgot my password and the reset email never arrives.", "account"),
    ("Please change the email address linked to my account.", "account"),
    ("How do I delete my account and all my personal data permanently?", "account"),
    ("I want to update my username but the option is grayed out.", "account"),
    ("Someone else may have access to my account, how do I secure it?", "account"),
    ("Can I merge two of my accounts into one profile?", "account"),
    ("I need to update my shipping address in my account settings.", "account"),
    ("How do I enable two-factor authentication on my account?", "account"),
    ("My profile picture won't upload no matter what format I use.", "account"),
    ("I'd like to deactivate my account temporarily while I'm on leave.", "account"),
]

# --- Held-out test tickets: 3 per category, never seen in training ---------
TEST = [
    ("Why does my receipt show a higher total than the price on the pricing page?", "billing"),
    ("I was charged for the premium plan but I only signed up for the basic one.", "billing"),
    ("Please issue a refund, I was billed for a service I canceled last week.", "billing"),
    ("The app keeps crashing whenever I try to attach a file.", "technical"),
    ("I'm stuck on a loading screen and the page never finishes loading.", "technical"),
    ("Every time I click save, I get an internal server error.", "technical"),
    ("What happens to my files if I downgrade my plan?", "account"),
    ("I can't remember the email I used to sign up, how do I recover my account?", "account"),
    ("How do I update the phone number on file for two-factor authentication?", "account"),
]

# --- The four prompt variants (README "Practical tasks", task 9) ----------
# Worded identically to the README so a transcription mistake can't change
# what you're actually testing. Pick yours with MY_VARIANT below.
PROMPT_VARIANTS = {
    1: ("Classify the support ticket into exactly one category: billing, "
        "technical, or account. Reply with only the single category word, "
        "nothing else."),
    2: ("Classify the support ticket into exactly one category -- billing "
        "(charges, refunds, invoices, payment methods), technical (errors, "
        "crashes, something broken or not loading), or account (login, "
        "password, profile, personal settings). Reply with only the single "
        "category word, nothing else."),
    3: ("Classify the support ticket into exactly one category: billing, "
        "technical, or account. First explain your reasoning in one "
        "sentence, then on a new line write only the category word."),
    4: ("You are a support-ticket router. Decide which team should receive "
        "this message: Billing, Technical, or Account. Respond with just "
        "that one word and nothing else."),
}

MY_VARIANT = 1  # TODO: set to your assigned number, 1-4 (see README)


def run_classical():
    vec = TfidfVectorizer()
    X_train = vec.fit_transform([text for text, _ in TRAIN])
    clf = LogisticRegression(max_iter=1000)

    t0 = time.perf_counter()
    clf.fit(X_train, [label for _, label in TRAIN])
    fit_time = time.perf_counter() - t0

    print("=== Classical ML (TF-IDF + LogisticRegression) ===")
    correct = 0
    predict_times = []
    for ticket_text, true_label in TEST:
        t0 = time.perf_counter()
        pred = clf.predict(vec.transform([ticket_text]))[0]
        predict_times.append(time.perf_counter() - t0)
        ok = pred == true_label
        correct += ok
        print(f"  [{'OK' if ok else 'MISS'}] true={true_label:10s} pred={pred:10s} {ticket_text}")

    print(f"\n  Accuracy: {correct}/{len(TEST)} = {correct / len(TEST):.1%}")
    print(f"  Training time (30 tickets, one-time): {fit_time * 1000:.1f} ms")
    print(f"  Inference time: {sum(predict_times) / len(predict_times) * 1000:.3f} ms/ticket\n")


def run_zero_shot_llm(system_prompt):
    llm = Llama.from_pretrained(
        repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename="*Q4_K_M.gguf",
        n_ctx=4096,
        verbose=False,
    )

    print("=== Zero-shot LLM (Phi-4-mini-instruct, no training examples) ===")
    correct = 0
    call_times = []
    for ticket_text, true_label in TEST:
        t0 = time.perf_counter()
        out = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": ticket_text},
            ],
            max_tokens=60, temperature=0.0,
        )
        call_times.append(time.perf_counter() - t0)
        raw = out["choices"][0]["message"]["content"].strip()
        # A real model doesn't always obey "reply with only the category
        # word" -- see this lesson's practical task 9 and task 8. This check
        # looks for the category word ANYWHERE in the reply, which is more
        # forgiving than the exact-match check a naive pipeline might use.
        ok = true_label in raw.lower()
        correct += ok
        print(f"  [{'OK' if ok else 'MISS'}] true={true_label:10s} raw={raw!r}")

    print(f"\n  Accuracy (category word found anywhere in reply): {correct}/{len(TEST)} = {correct / len(TEST):.1%}")
    print(f"  Inference time: {sum(call_times) / len(call_times):.3f} s/ticket")


if __name__ == "__main__":
    run_classical()

    if MY_VARIANT is None:
        raise SystemExit(
            "Set MY_VARIANT at the top of this file to your assigned prompt "
            "number (1-4) before running the LLM half -- see the README's "
            "'Practical tasks', task 9."
        )
    run_zero_shot_llm(PROMPT_VARIANTS[MY_VARIANT])

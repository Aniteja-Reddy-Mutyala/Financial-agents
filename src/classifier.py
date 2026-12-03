"""Tiny intent classifier for financial compliance queries.

Stands in for the transformer-based intent/sentiment classification in the
original project. Trained on a handful of labeled example queries so the
pipeline has a real (if small) ML component instead of hand-written if/else.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression

TRAIN_EXAMPLES = [
    ("do we need to file a sar for this wire transfer", "sar_filing"),
    ("when must a suspicious activity report be submitted", "sar_filing"),
    ("sar filing deadline after detection", "sar_filing"),
    ("what is the threshold for filing a currency transaction report", "ctr_filing"),
    ("ctr requirements for cash deposits over 10000", "ctr_filing"),
    ("does a $12000 cash deposit trigger a ctr", "ctr_filing"),
    ("what records must a bank keep on wire transfers", "recordkeeping"),
    ("how long do we retain customer due diligence records", "recordkeeping"),
    ("recordkeeping requirements for funds transfers", "recordkeeping"),
    ("what does a bank's aml compliance program need to include", "aml_program"),
    ("minimum requirements for an anti-money laundering program", "aml_program"),
    ("do we need a designated compliance officer for bsa", "aml_program"),
    ("can we share suspicious activity information with another bank", "info_sharing"),
    ("rules on sharing sar information between financial institutions", "info_sharing"),
    ("what are the requirements for electronic signatures on FDA records", "fda_e_records"),
    ("does our electronic record system need an audit trail for 21 CFR part 11", "fda_e_records"),
    ("validation requirements for electronic signature components and controls", "fda_e_records"),
    ("what safeguards does HIPAA require for protected health information", "hipaa_privacy_security"),
    ("minimum necessary standard for disclosing patient health information", "hipaa_privacy_security"),
    ("administrative requirements for a HIPAA privacy and security program", "hipaa_privacy_security"),
    ("does the CEO need to certify internal control over financial reporting", "sox_internal_controls"),
    ("sox 404 management assessment of internal controls", "sox_internal_controls"),
    ("CFO certification requirements for quarterly SEC filings", "sox_internal_controls"),
    # Added after judge triage: the 3 original examples per class let
    # incidental words ("file", "wire transfer", "customer identification",
    # "financial", "filing") outvote the actual topic. These pair the topic
    # word with the confusable context so it no longer dominates.
    ("do we need to file a ctr for a 15000 wire transfer", "ctr_filing"),
    ("is a cashier's check purchase in currency reportable under the ctr rules", "ctr_filing"),
    ("what is the ctr threshold for a money order purchase", "ctr_filing"),
    ("does a currency exchange of 11000 require a currency transaction report", "ctr_filing"),
    ("what should we do about a cash deposit structured to avoid reporting thresholds", "sar_filing"),
    ("customer cash deposit inconsistent with their known business, what should we do", "sar_filing"),
    ("does a rapid series of similar unexplained transactions require a sar", "sar_filing"),
    ("how long must we retain funds transfer records for a domestic wire transfer", "recordkeeping"),
    ("retention period for payment order originator information", "recordkeeping"),
    ("are we permitted to disclose sar information to a law enforcement agency", "info_sharing"),
    ("can we share customer identification information with a correspondent bank", "info_sharing"),
    ("can we disclose the existence of a law enforcement inquiry to a foreign financial institution", "info_sharing"),
    ("disclosing suspicious activity details to a grand jury or regulatory examiner", "info_sharing"),
    ("what must an aml program include regarding customer due diligence procedures", "aml_program"),
    ("does the principal executive officer need to sign off on disclosure controls each quarter", "sox_internal_controls"),
    ("what is required of the principal financial officer regarding material weaknesses", "sox_internal_controls"),
    ("what safeguards apply when phi is shared with a business associate", "hipaa_privacy_security"),
    ("what administrative safeguards must a business associate have for phi", "hipaa_privacy_security"),
    ("do we need to file a sar for a money order purchase linked to a high-risk jurisdiction", "sar_filing"),
    ("does a shell company's unexplained cashier's check purchase require a sar", "sar_filing"),
    ("a customer's wire transfer is linked to a high-risk jurisdiction, what should we do", "sar_filing"),
]

VARIED_EXAMPLES = [
    # sar_filing
    ("a customer is wiring money through several shell accounts with no clear purpose, are we obliged to report it", "sar_filing"),
    ("how long do we have after discovering possible fraud to send in a suspicious activity report", "sar_filing"),
    ("a loan officer noticed falsified pay stubs on an application, must the bank report it", "sar_filing"),
    ("we saw possible identity theft on a new account, do we have to report to FinCEN", "sar_filing"),
    ("what dollar amount makes insider abuse reportable on a SAR", "sar_filing"),
    ("a client made odd transfers to a sanctioned country, what filing is expected of us", "sar_filing"),
    ("we keep seeing the same suspicious pattern each month, do we file again", "sar_filing"),
    ("what should be written in the narrative section of the report on suspicious transactions", "sar_filing"),
    ("a customer got nervous and cancelled a big transaction when we asked questions, do we report", "sar_filing"),
    ("must we report suspected elder financial exploitation to the government", "sar_filing"),
    ("does a large unexplained cash deposit by a cash-heavy business call for a SAR rather than a CTR", "sar_filing"),
    ("a customer made an unexplained currency exchange with no business reason, what should we do about it", "sar_filing"),
    ("cash-intensive business with an odd, unexplained deposit, does it require a suspicious activity report", "sar_filing"),
    # ctr_filing
    ("a shop owner dropped off a bag of bills at the teller window, what report is required", "ctr_filing"),
    ("how long do we have to e-file a report on a big cash transaction", "ctr_filing"),
    ("do two cash withdrawals the same day from one account get combined for the reporting limit", "ctr_filing"),
    ("at what cash amount does the bank have to notify the government", "ctr_filing"),
    ("which retail customers qualify for the exempt customer list for cash reports", "ctr_filing"),
    ("a courier delivered cash for a client's account, who is listed as conducting the transaction", "ctr_filing"),
    ("does an ATM cash deposit count toward the daily cash total", "ctr_filing"),
    ("what is the fine for missing the deadline on a cash report", "ctr_filing"),
    ("customer cashed a check for 20000 in currency, is a form needed", "ctr_filing"),
    ("information about the person who made a large cash deposit that goes on the form", "ctr_filing"),
    # recordkeeping
    ("how many years must a bank retain copies of cancelled checks", "recordkeeping"),
    ("which details of a payment order must the originating bank store", "recordkeeping"),
    ("can stored records be held at a vendor's data center instead of at the bank", "recordkeeping"),
    ("what must be documented about the buyer when selling a traveler's check for currency", "recordkeeping"),
    ("how long do loan application files have to be preserved", "recordkeeping"),
    ("may a bank scan its paper account documents and shred the originals", "recordkeeping"),
    ("records needed to reconstruct a customer's deposits and withdrawals for examiners", "recordkeeping"),
    ("how soon must stored account records be produced when regulators request them", "recordkeeping"),
    ("what taxpayer identification details must be on file for each account", "recordkeeping"),
    ("retention period starts at which date for closed account files", "recordkeeping"),
    # aml_program
    ("what are the basic components that every bank anti-laundering compliance program must contain", "aml_program"),
    ("does the board have to sign off on the money laundering prevention policy", "aml_program"),
    ("is an outside review of our BSA controls mandatory and how frequently", "aml_program"),
    ("how often should employees be trained on money laundering red flags", "aml_program"),
    ("whom should we appoint to oversee daily BSA compliance", "aml_program"),
    ("steps in a customer identification program for new accounts", "aml_program"),
    ("must we identify the owners behind a company that opens an account", "aml_program"),
    ("do small banks need a formal written anti money laundering program", "aml_program"),
    ("how do we show examiners that our compliance program for money laundering works", "aml_program"),
    ("enhanced due diligence for high risk customers and foreign correspondent accounts", "aml_program"),
    # info_sharing
    ("can we trade information with another bank on a client both of us suspect of laundering", "info_sharing"),
    ("what has to be filed with FinCEN before voluntarily exchanging suspicious customer information with peers", "info_sharing"),
    ("who can be told that a suspicious report exists", "info_sharing"),
    ("can a suspicious activity filing be passed on to the bank's holding company", "info_sharing"),
    ("must we hand over supporting documents of a report when a law enforcement agency asks", "info_sharing"),
    ("is it illegal to warn a customer that we reported them", "info_sharing"),
    ("who inside the bank is permitted to view a filed report", "info_sharing"),
    ("does the safe harbor protect a bank that discloses a suspected violation to authorities", "info_sharing"),
    ("can a civil court order us to produce a report we filed", "info_sharing"),
    ("sharing with a foreign branch or subsidiary of the institution", "info_sharing"),
    # fda_e_records
    ("does a typed name in our laboratory software count as a legally binding signature for FDA", "fda_e_records"),
    ("what elements must appear on an electronically signed record", "fda_e_records"),
    ("how do we limit access to our electronic manufacturing records to authorized people", "fda_e_records"),
    ("do computerized systems producing regulated records need to be validated", "fda_e_records"),
    ("must electronic records remain retrievable for as long as the paper ones would be", "fda_e_records"),
    ("is a thumbprint scan acceptable instead of a password for signing", "fda_e_records"),
    ("computer generated time stamps for operator entries that never hide earlier values", "fda_e_records"),
    ("can colleagues share one login to sign off on electronic batch data", "fda_e_records"),
    ("what must we give an FDA inspector who asks to see our electronic records", "fda_e_records"),
    ("password aging and unique user identification for signing electronic records", "fda_e_records"),
    # hipaa_privacy_security
    ("may a nurse tell a patient's relatives about their condition without written consent", "hipaa_privacy_security"),
    ("what is a covered entity required to do after a data breach exposes patient files", "hipaa_privacy_security"),
    ("is encryption required for emailing patient health details", "hipaa_privacy_security"),
    ("what must a vendor agree to in a business associate contract", "hipaa_privacy_security"),
    ("what rights do patients have to see and amend their medical files", "hipaa_privacy_security"),
    ("what must the notice we hand to patients about how we use their information include", "hipaa_privacy_security"),
    ("physical and technical safeguards for servers storing patient information", "hipaa_privacy_security"),
    ("when can protected health information be released to police or in court", "hipaa_privacy_security"),
    ("how should a researcher de-identify health data before using it", "hipaa_privacy_security"),
    ("how long does a hospital have to report a breach to HHS and to the affected patients", "hipaa_privacy_security"),
    # sox_internal_controls
    ("which officers must personally vouch for the accuracy of our quarterly financial reports", "sox_internal_controls"),
    ("what must management assess and report each year about its financial reporting controls", "sox_internal_controls"),
    ("is an external accounting firm barred from doing certain non-audit work for a public company", "sox_internal_controls"),
    ("who must serve on the audit committee of a listed company", "sox_internal_controls"),
    ("can a listed company lend money to its executive officers", "sox_internal_controls"),
    ("when must executives repay compensation after a restatement", "sox_internal_controls"),
    ("what protects an employee who reports securities fraud inside a listed company", "sox_internal_controls"),
    ("criminal penalties for shredding documents during a federal investigation of a public company", "sox_internal_controls"),
    ("what is a material weakness in internal control over financial reporting", "sox_internal_controls"),
    ("how often must the lead auditor of a public company be rotated", "sox_internal_controls"),
]

# Issue #25: sar_filing vs info_sharing swap. The split is the *act*: whether
# to file/report/detect (sar_filing) vs who may be told, shown or given the
# report or customer data (info_sharing). Hand-written, not copied from
# eval/intent_dev.json, intent_heldout.json or intent_sar_info_fresh.json.
SAR_INFO_EXAMPLES = [
    ("our analyst saw odd activity on an account, do we have to submit a report to the government", "sar_filing"),
    ("the bank suspects a customer is moving criminal proceeds, what must we file and by when", "sar_filing"),
    ("is a bank required to report suspected fraud committed by an insider", "sar_filing"),
    ("what facts trigger the duty to file a report on suspicious transactions", "sar_filing"),
    ("a customer presented counterfeit documents to open an account, is a filing required", "sar_filing"),
    ("how long may we wait to submit the report once we decide a transaction looks suspicious", "sar_filing"),
    ("do ongoing suspicious transactions on the same account need another filing", "sar_filing"),
    ("who may we tell that a suspicious report was filed on a customer", "info_sharing"),
    ("is the bank allowed to reveal to the subject that a suspicious report exists", "info_sharing"),
    ("we received a subpoena asking for suspicious reports about a client, can we hand them over", "info_sharing"),
    ("what must we do before we voluntarily exchange information about a customer with another institution", "info_sharing"),
    ("which people at the bank can be informed that a report was filed", "info_sharing"),
    ("when a federal agency sends a list of names to search our records, what do we do", "info_sharing"),
    ("may we give a filed suspicious report to an outside auditor or a parent company", "info_sharing"),
    ("is an institution protected from liability when it passes along suspicions to another bank", "info_sharing"),
    ("can banks compare notes on a shared customer they both suspect of laundering money", "info_sharing"),
]

LABEL_DESCRIPTIONS = {
    "sar_filing": "Suspicious Activity Report (SAR) filing obligations",
    "ctr_filing": "Currency Transaction Report (CTR) filing obligations",
    "recordkeeping": "BSA recordkeeping requirements",
    "aml_program": "AML compliance program requirements",
    "info_sharing": "Inter-institution suspicious-activity information sharing",
    "fda_e_records": "FDA electronic records and electronic signature requirements (21 CFR Part 11)",
    "hipaa_privacy_security": "HIPAA Privacy and Security Rule requirements for protected health information",
    "sox_internal_controls": "Sarbanes-Oxley internal control and executive certification requirements",
}


class IntentClassifier:
    @staticmethod
    def describe(label):
        return LABEL_DESCRIPTIONS.get(label, label)

    def __init__(self):
        examples = TRAIN_EXAMPLES + VARIED_EXAMPLES + SAR_INFO_EXAMPLES
        texts = [t for t, _ in examples]
        labels = [l for _, l in examples]
        # Word 1-2grams plus char 3-5grams (issue #23): the char grams
        # catch morphology/paraphrase ("report"/"reported"/"reporting")
        # that the small word vocabulary misses on conversational queries.
        self.vectorizer = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
        ])
        X = self.vectorizer.fit_transform(texts)
        self.model = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.model.fit(X, labels)

    def predict(self, query):
        X = self.vectorizer.transform([query])
        label = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]
        confidence = float(max(proba))
        return {
            "intent": label,
            "description": LABEL_DESCRIPTIONS.get(label, label),
            "confidence": confidence,
            # Whether the query shared ANY vocabulary with the training
            # set (word-vocabulary nnz > 0; char grams match almost any text) — not the same thing as `confidence`. A
            # genuinely correct classification can legitimately have low
            # confidence (softmax over 8 classes with a tiny training
            # set), but has_signal=False means the model had literally
            # nothing real to go on and its top guess is pure intercept-
            # driven noise. planner_node uses this to decide whether the
            # intent description is trustworthy enough to pad the
            # retrieval query with — see edit-compliance-graph.
            "has_signal": bool(self.vectorizer.transformer_list[0][1].transform([query]).nnz > 0),
        }


if __name__ == "__main__":
    clf = IntentClassifier()
    for q in [
        "do I have to file a SAR for a $50,000 unexplained wire",
        "what's the CTR threshold again",
        "how long do we keep wire transfer records",
    ]:
        print(q, "->", clf.predict(q))

# Judge hand-labelling sample (issue #19)

For each case write `correct` or `incorrect` after `YOUR VERDICT:` (leave blank to skip).

**Definition.** CORRECT = the answer is substantively correct and genuinely responsive to the question, not just name-dropping the right section; it is checked against the retrieved regulatory text shown, and an answer that contradicts that text, or states a threshold/deadline/requirement the text does not support, is INCORRECT. (Taken from the judge prompt in eval/llm_judge.py.)

---

### Case 221 (1/40) - intent: ctr_filing

**Query:** Does a $10,500 currency exchange by a longtime business customer trigger a CTR?

**Model's answer:**

> Based on the excerpts from 31 CFR 1010.330, a $10,500 currency exchange by a longtime business customer does not trigger a Currency Transaction Report (CTR) because the reporting requirement only applies to transactions exceeding $10,000. However, under 31 CFR 1020.315, banks still need to monitor for suspicious activities, even if the amount isn't over $10,000, especially if there are unusual patterns in transactions.
> 
> Citations: 31 CFR 1010.330, 31 CFR 1010.310, 31 CFR 1020.315

**Retrieved evidence the judge saw:**

- `31 CFR 1010.310`: Sections 1010.310 through 1010.314 set forth the rules for the reporting by financial institutions of transactions in currency. Unless otherwise indicated, the transactions in currency reporting requirements in §§ 1010.310 through 1010.314 apply to all financial institutions. Each financial institution should refer to subpart C of its chapter X part for any additional transactions in currency reporting requirements.

- `31 CFR 1010.330`: Assuming that in the ordinary course of business each betting window (or a central unit linking windows) does not have reason to know the identity of persons making wagers at other betting windows, each betting window would be deemed to be a separate currency recipient under paragraph (c)(13)(i) of this section. As no individual recipient received currency in excess of $10,000, no report need be made by P under this section. (d) Exceptions to the reporting requirements of 31 U.S.C. 5331—(1) Receipt is made with respect to a foreign currency transaction—(i) In general. [...] (a) Reporting requirement—(1) Reportable transactions—(i) In general. Any person (solely for purposes of section 5331 o [...]

- `31 CFR 1020.315`: Thus, for example, a sharp increase from one year to the next in the gross total of currency transactions made by an exempt customer, or similarly anomalous transactions trends or patterns, may trigger the obligation of a bank under § 1020.320. (2) Consistent with its annual review obligations under paragraph (d) of this section, a bank shall establish and maintain a monitoring system that is reasonably designed to detect, for each account of a non-listed business or payroll customer, those transactions in currency involving such account that would require a bank to file a suspicious transaction report. [...] and (iii) Is incorporated or organized under the laws of the United States or a Sta [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason: $10,500 exceeds $10,000 so a CTR is triggered (1010.311); answer says it is not, self-contradictory.

---

### Case 544 (2/40) - intent: recordkeeping

**Query:** How long must we retain wire transfer originator information for a payment order we received as a beneficiary's bank?

**Model's answer:**

> As a beneficiary's bank, you must retain the wire transfer originator information for five years, as specified in § 1020.220(ii) for the customer identification program requirements. This includes details like the name and address of the originator, which should be kept retrievable by the originator's name or account number, as outlined in § 1020.410(ii) and (5). This retention period ensures compliance with the necessary recordkeeping and identity verification requirements.
> 
> Citations: 31 CFR 1020.410, 31 CFR 1010.410, 31 CFR 1020.220

**Retrieved evidence the judge saw:**

- `31 CFR 1010.410`: (i) For each transmittal order that it accepts as a transmittor's financial institution, a financial institution shall obtain and retain either the original or a microfilm, other copy, or electronic record of the following information relating to the transmittal order: (A) The name and address of the transmittor; (B) The amount of the transmittal order; (C) The execution date of the transmittal order; (D) Any payment instructions received from the transmittor with the transmittal order; (E) The identity of the recipient's financial institution; (F) As many of the following items as are received with the transmittal order: [...] (D) Any payment instructions received from the transmittor with  [...]

- `31 CFR 1020.220`: The CIP must contain procedures for verifying the identity of the customer, using information obtained in accordance with paragraph (a)(2)(i) of this section, within a reasonable time after the account is opened. The procedures must describe when the bank will use documents, non-documentary methods, or a combination of both methods as described in this paragraph (a)(2)(ii). (A) Verification through documents. For a bank relying on documents, the CIP must contain procedures that set forth the documents that the bank will use. These documents may include: (1) For an individual, unexpired government-issued identification evidencing nationality or residence and bearing a photograph or similar sa [...]

- `31 CFR 1020.410`: (i) For each payment order that it accepts as an originator's bank, a bank shall obtain and retain either the original or a copy, or electronic record of the following information relating to the payment order: (A) The name and address of the originator; (B) The amount of the payment order; (C) The execution date of the payment order; (D) Any payment instructions received from the originator with the payment order; (E) The identity of the beneficiary's bank; and (F) As many of the following items as are received with the payment order: [...] (a) Each agent, agency, branch, or office located within the United States of a bank is subject to the requirements of this paragraph (a) with respect t [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason: Cites CIP (1020.220) for a 5-year period and originator-bank text; evidence does not support the retention claim.

---

### Case 855 (3/40) - intent: recordkeeping

**Query:** What records must a bank keep for a payment order we originated of $5,000 or more?

**Model's answer:**

> For a payment order of $5,000 or more that you originated, your bank must keep records including the originator's name and address, the payment order amount, the execution date, any payment instructions received, the identity of the beneficiary's bank, and as many of the following as were provided: the beneficiary's name and address, account number, or any other specific identifier (31 CFR 1020.410(a)(i)(1)-(6)). These records must be retained for a period not exceeding five years as required by the Secretary (31 CFR 1010.410(d)).
> 
> Citations: 31 CFR 1020.410, 31 CFR 1020.400, 31 CFR 1010.410

**Retrieved evidence the judge saw:**

- `31 CFR 1010.410`: (d) A record of such information for such period of time as the Secretary may require in an order issued under § 1010.370(a), not to exceed five years. (e) Nonbank financial institutions. Each agent, agency, branch, or office located within the United States of a financial institution other than a bank is subject to the requirements of this paragraph (e) with respect to a transmittal of funds in the amount of $3,000 or more: (1) Recordkeeping requirements. (i) For each transmittal order that it accepts as a transmittor's financial institution, a financial institution shall obtain and retain either the original or a microfilm, other copy, or electronic record of the following information rela [...]

- `31 CFR 1020.400`: Banks are subject to the recordkeeping requirements set forth and cross referenced in this subpart. Banks should also refer to subpart D of part 1010 of this chapter for recordkeeping requirements contained in that subpart which apply to banks.

- `31 CFR 1020.410`: (a) Each agent, agency, branch, or office located within the United States of a bank is subject to the requirements of this paragraph (a) with respect to a funds transfer in the amount of $3,000 or more, and is required to retain either the original or a copy or reproduction of each of the following: (1) Recordkeeping requirements. (i) For each payment order that it accepts as an originator's bank, a bank shall obtain and retain either the original or a copy, or electronic record of the following information relating to the payment order: (A) The name and address of the originator; (B) The amount of the payment order; (C) The execution date of the payment order; [...] (6) A record of each re [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** correct

AI reason (v2 second pass, full 1500-char evidence): unchanged. Item list matches 1020.410(a)(1)(i) in evidence; $3,000 threshold covers $5,000; 'not exceeding five years' is loosely worded (real source is 1010.430(d)). Minor flaw.

---

### Case 651 (4/40) - intent: fda_e_records

**Query:** What does the FDA require for data integrity check of clinical trial records?

**Model's answer:**

> For data integrity checks of clinical trial records, the FDA requires that electronic records meet the criteria set out in 21 CFR Part 11. This means that the records must be trustworthy and reliable, and the agency will consider them equivalent to paper records if they comply with the part's requirements. Specifically, the part mandates that electronic records and signatures be equivalent to handwritten ones, unless otherwise specified (21 CFR 11.1(c)).
> 
> Citations: 21 CFR 11.1, 45 CFR 164.514, 31 CFR 1010.955

**Retrieved evidence the judge saw:**

- `21 CFR 11.1`: (d) Electronic records that meet the requirements of this part may be used in lieu of paper records, in accordance with § 11.2, unless paper records are specifically required. (e) Computer systems (including hardware and software), controls, and attendant documentation maintained under this part shall be readily available for, and subject to, FDA inspection. (f) This part does not apply to records required to be established or maintained by §§ 1.326 through 1.368 of this chapter. Records that satisfy the requirements of part 1, subpart J of this chapter, but that also are required under other applicable statutory provisions or regulations, remain subject to this part. [...] (c) Where electro [...]

- `31 CFR 1010.955`: The agency shall establish and maintain a permanent, auditable system of standardized records for requests pursuant to paragraph (b) of this section, including, for each request, the date of the request, the name of the individual who makes the request, the reason for the request, any disclosure of such information made by or to the requesting agency, and information or references to such information sufficient to reconstruct the reasons for the request. (F) Restrictions on personnel access to information. The agency shall restrict access to information obtained from FinCEN pursuant to this section to personnel— (1) Who are directly engaged in the activity for which the information was reque [...]

- `45 CFR 164.514`: Link to an amendment published at 91 FR 74964, Nov. 19, 2026. (a) Standard: De-identification of protected health information. Health information that does not identify an individual and with respect to which there is no reasonable basis to believe that the information can be used to identify an individual is not individually identifiable health information. (b) Implementation specifications: Requirements for de-identification of protected health information. A covered entity may determine that health information is not individually identifiable health information only if: (1) A person with appropriate knowledge of and experience with generally accepted statistical and scientific principles  [...]

*Judge hint: answer should cite a regulation starting with "21 CFR 11".*

**YOUR VERDICT:** incorrect

AI reason: Generic equivalence of e-records; does not answer data-integrity checks; cites irrelevant HIPAA/FinCEN regs.

---

### Case 535 (5/40) - intent: hipaa_privacy_security

**Query:** What are a physician practice's obligations when protected health information is included in a research dataset?

**Model's answer:**

> When including protected health information in a research dataset, a physician practice must ensure that it either has a data use agreement in place (45 CFR 164.514(e)(4)) or has received a waiver for certain identifiers under specific conditions (45 CFR 164.512(b)(2)). The practice must also ensure that the research could not practicably be conducted without access to the protected health information and that the identifiers will not be reused or disclosed beyond the research purposes (45 CFR 164.512(b)(3)).
> 
> Citations: 45 CFR 164.514, 45 CFR 164.512, 45 CFR 164.502

**Retrieved evidence the judge saw:**

- `45 CFR 164.502`: The business associate may not use or disclose protected health information in a manner that would violate the requirements of this subpart, if done by the covered entity, except for the purposes specified under § 164.504(e)(2)(i)(A) or (B) if such uses or disclosures are permitted by its contract or other arrangement. (4) Business associates: Required uses and disclosures. A business associate is required to disclose protected health information: (i) When required by the Secretary under subpart C of part 160 of this subchapter to investigate or determine the business associate's compliance with this subchapter. [...] A business associate is required to disclose protected health information: [...]

- `45 CFR 164.512`: Link to an amendment published at 91 FR 74963, Nov. 19, 2026. Except as provided by § 164.502(a)(5)(iii), a covered entity may use or disclose protected health information without the written authorization of the individual, as described in § 164.508, or the opportunity for the individual to agree or object as described in § 164.510, in the situations covered by this section, subject to the applicable requirements of this section and § 164.509. When the covered entity is required by this section to inform the individual of, or when the individual may agree to, a use or disclosure permitted by this section, the covered entity's information and the individual's agreement may be given verbally. [...]

- `45 CFR 164.514`: (A) Develop criteria designed to limit the protected health information disclosed to the information reasonably necessary to accomplish the purpose for which disclosure is sought; and (B) Review requests for disclosure on an individual basis in accordance with such criteria. (iii) A covered entity may rely, if such reliance is reasonable under the circumstances, on a requested disclosure as the minimum necessary for the stated purpose when: (A) Making disclosures to public officials that are permitted under § 164.512, if the public official represents that the information requested is the minimum necessary for the stated purpose(s); (B) The information is requested by another covered entity; [...]

*Judge hint: answer should cite a regulation starting with "45 CFR".*

**YOUR VERDICT:** incorrect

AI reason: Attributes research waiver to 164.512(b)(2) (not supported; research is 164.512(i)); evidence shows nothing on research.

---

### Case 48 (6/40) - intent: recordkeeping

**Query:** Are customer due diligence records required to be retained for a payment order we originated?

**Model's answer:**

> For a payment order you originated, you're required to retain records of the payment order itself, as per § 1020.410(ii) and (iii). If the originator is not an established customer, you must verify the identity of the person placing the order, as detailed in § 1020.410(ii). These records are crucial for compliance with customer due diligence requirements, as outlined in § 1010.955.
> 
> Citations: 31 CFR 1020.410, 31 CFR 1010.955, 31 CFR 1010.410

**Retrieved evidence the judge saw:**

- `31 CFR 1010.410`: (D) Any payment instructions received from the transmittor with the transmittal order; (E) The identity of the recipient's financial institution; (F) As many of the following items as are received with the transmittal order: 1 1 For transmittals of funds effected through the Federal Reserve's Fedwire funds transfer system by a domestic broker or dealers in securities, only one of the items is required to be retained, if received with the transmittal order, until such time as the bank that sends the order to the Federal Reserve Bank completes its conversion to the expanded Fedwire message format. (1) The name and address of the recipient; (2) The account number of the recipient; [...] This in [...]

- `31 CFR 1010.955`: (iv) For purposes of this paragraph (b)(3), an intelligence activity authorized under the laws of a foreign country is an activity conducted by a foreign government agency that is authorized under a foreign legal authority comparable to Executive Order 12333 that is applicable to the agency. (4) Disclosure to facilitate compliance with customer due diligence requirements—(i) Financial institutions. Upon receipt of a request from a financial institution subject to customer due diligence requirements under applicable law for information reported pursuant to § 1010.380 to be used in facilitating compliance with such requirements, FinCEN may disclose the information to the financial institution  [...]

- `31 CFR 1020.410`: (D) Any payment instructions received from the originator with the payment order; (E) The identity of the beneficiary's bank; and (F) As many of the following items as are received with the payment order: 1 1 For funds transfers effected through the Federal Reserve's Fedwire funds transfer system, only one of the items is required to be retained, if received with the payment order, until such time as the bank that sends the order to the Federal Reserve Bank completes its conversion to the expanded Fedwire message format. (1) The name and address of the beneficiary; (2) The account number of the beneficiary; and (3) Any other specific identifier of the beneficiary. [...] 1 1 For funds transfe [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason: Conflates payment-order records with CDD; cites 1010.955 (FinCEN disclosure rule) as CDD recordkeeping.

---

### Case 847 (7/40) - intent: fda_e_records

**Query:** What does the FDA require for system access control of device history records?

**Model's answer:**

> For system access control of device history records, the FDA requires that closed systems employ procedures and controls to limit access to authorized individuals (21 CFR 11.10(d)). This includes the use of secure, computer-generated, time-stamped audit trails to independently record operator entries and actions (21 CFR 11.10(e)). These audit trails must be retained for the duration required for the electronic records and made available for FDA review and copying.
> 
> Citations: 21 CFR 11.1, 21 CFR 11.10, 45 CFR 164.312

**Retrieved evidence the judge saw:**

- `21 CFR 11.1`: (d) Electronic records that meet the requirements of this part may be used in lieu of paper records, in accordance with § 11.2, unless paper records are specifically required. (e) Computer systems (including hardware and software), controls, and attendant documentation maintained under this part shall be readily available for, and subject to, FDA inspection. (f) This part does not apply to records required to be established or maintained by §§ 1.326 through 1.368 of this chapter. Records that satisfy the requirements of part 1, subpart J of this chapter, but that also are required under other applicable statutory provisions or regulations, remain subject to this part. [...] (c) Where electro [...]

- `21 CFR 11.10`: Such audit trail documentation shall be retained for a period at least as long as that required for the subject electronic records and shall be available for agency review and copying. (f) Use of operational system checks to enforce permitted sequencing of steps and events, as appropriate. (g) Use of authority checks to ensure that only authorized individuals can use the system, electronically sign a record, access the operation or computer system input or output device, alter a record, or perform the operation at hand. (h) Use of device (e.g., terminal) checks to determine, as appropriate, the validity of the source of data input or operational instruction. [...] (a) Validation of systems t [...]

- `45 CFR 164.312`: A covered entity or business associate must, in accordance with § 164.306: (a)(1) Standard: Access control. Implement technical policies and procedures for electronic information systems that maintain electronic protected health information to allow access only to those persons or software programs that have been granted access rights as specified in § 164.308(a)(4). (2) Implementation specifications: (i) Unique user identification (Required). Assign a unique name and/or number for identifying and tracking user identity. (ii) Emergency access procedure (Required). Establish (and implement as needed) procedures for obtaining necessary electronic protected health information during an emergenc [...]

*Judge hint: answer should cite a regulation starting with "21 CFR 11".*

**YOUR VERDICT:** correct

AI reason: Access limiting 11.10(d) and audit trails 11.10(e) are supported by the evidence.

---

### Case 1147 (8/40) - intent: recordkeeping

**Query:** How long must we retain funds transfer records for an international funds transfer?

**Model's answer:**

> For international funds transfers over $10,000, you must retain the records per § 1010.410(c) and (d) for the period the Secretary may require, not to exceed five years. This applies to both bank and nonbank financial institutions handling such transactions, as detailed in § 1020.410(6) for banks. Essentially, you're looking at a retention period of up to five years for these records.
> 
> Citations: 31 CFR 1010.410, 31 CFR 1010.420, 31 CFR 1020.410

**Retrieved evidence the judge saw:**

- `31 CFR 1010.410`: (ii) If the proceeds are delivered other than in person, the recipient's financial institution shall retain a copy of the check or other instrument used to effect payment, or the information contained thereon, as well as the name and address of the person to which it was sent. (4) Retrievability. The information that a transmittor's financial institution must retain under paragraphs (e)(1)(i) and (e)(2) of this section shall be retrievable by the transmittor's financial institution by reference to the name of the transmittor. If the transmittor is an established customer of the transmittor's financial institution and has an account used for transmittals of funds, then the information also sh [...]

- `31 CFR 1010.420`: Records of accounts required by § 1010.350 to be reported to the Commissioner of Internal Revenue shall be retained by each person having a financial interest in or signature or other authority over any such account. Such records shall contain the name in which each such account is maintained, the number or other designation of such account, the name and address of the foreign bank or other person with whom such account is maintained, the type of such account, and the maximum value of each such account during the reporting period. Such records shall be retained for a period of 5 years and shall be kept at all times available for inspection as authorized by law. [...] Such records shall conta [...]

- `31 CFR 1020.410`: The information that a beneficiary's bank must retain under paragraphs (a)(1)(iii) and (a)(3) of this section shall be retrievable by the beneficiary's bank by reference to the name of the beneficiary. If the beneficiary is an established customer of the beneficiary's bank and has an account used for funds transfers, then the information also shall be retrievable by account number. This information need not be retained in any particular manner, so long as the bank is able to retrieve the information required by this paragraph, either by accessing funds transfer records directly or through reference to some other record maintained by the bank. (5) Verification. [...] (a) Each agent, agency, b [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason: Invents 'over $10,000' scope; evidence shown for 1010.410/1010.420 does not support the stated retention basis.

---

### Case 585 (9/40) - intent: sox_internal_controls

**Query:** What is required of the registrant's management regarding the scope of management's assessment before a filing?

**Model's answer:**

> For a registrant's management, the scope of the assessment before filing under the Sarbanes-Oxley Act includes evaluating any changes in internal control over financial reporting that occurred during the fiscal quarters or year, if applicable, and that have materially affected or are likely to materially affect internal controls, as required by § 17 CFR 240.13a-15(d). Management, with the participation of the principal executive and financial officers, must certify the effectiveness of these controls in the annual and quarterly reports, as detailed in §§ 17 CFR 240.13a-14(b) and 17 CFR 240.15d-14(b).
> 
> Citations: 17 CFR 240.13a-15, 17 CFR 240.13a-14, 17 CFR 240.15d-14

**Retrieved evidence the judge saw:**

- `17 CFR 240.13a-14`: (c) A person required to provide a certification specified in paragraph (a), (b) or (d) of this section may not have the certification signed on his or her behalf pursuant to a power of attorney or other form of confirming authority. (d) Each annual report and transition report filed on Form 10-K (§ 249.310 of this chapter) by an asset-backed issuer under section 13(a) of the Act (15 U.S.C. 78m(a)) must include a certification in the form specified in the applicable exhibit filing requirements of such report and such certification must be filed as an exhibit to such report. [...] 78m(a)) must include a certification in the form specified in the applicable exhibit filing requirements of such  [...]

- `17 CFR 240.13a-15`: and (2) In the case of an investment company registered under section 8 of the Investment Company Act of 1940 (15 U.S.C. 80a-8), within the 90-day period prior to the filing date of each report requiring certification under § 270.30a-2 of this chapter. (c) The management of each such issuer, that either had been required to file an annual report pursuant to section 13(a) or 15(d) of the Act (15 U.S.C. [...] 80a-8), within the 90-day period prior to the filing date of each report requiring certification under § 270.30a-2 of this chapter. (c) The management of each such issuer, that either had been required to file an annual report pursuant to section 13(a) or 15(d) of the Act (15 U.S.C.

- `17 CFR 240.15d-14`: (c) A person required to provide a certification specified in paragraph (a), (b) or (d) of this section may not have the certification signed on his or her behalf pursuant to a power of attorney or other form of confirming authority. (d) Each annual report and transition report filed on Form 10-K (§ 249.310 of this chapter) by an asset-backed issuer under section 15(d) of the Act (15 U.S.C. 78o(d)) must include a certification in the form specified in the applicable exhibit filing requirements of such report and such certification must be filed as an exhibit to such report. [...] 78o(d)) must include a certification in the form specified in the applicable exhibit filing requirements of such  [...]

*Judge hint: answer should cite a regulation starting with "17 CFR".*

**YOUR VERDICT:** incorrect

AI reason (v2 second pass, full 1500-char evidence): unchanged. Full evidence is nearly empty (13a-15(c) cut off); answer describes change-evaluation (d) and certification, not the scope of the assessment, and nothing shown supports it.

---

### Case 697 (10/40) - intent: hipaa_privacy_security

**Query:** What are a covered entity's obligations when protected health information is disclosed in response to a subpoena?

**Model's answer:**

> When a covered entity discloses protected health information in response to a subpoena, it must ensure that the disclosure is compliant with 45 CFR 164.512(f)(1)(ii)(B) and (C), which permits such disclosures when the information is required by law and is relevant, specific, and material to a legitimate law enforcement inquiry. The covered entity must also adhere to the general rules in 45 CFR 164.502(vi)(B), ensuring that the disclosure is permitted under the HIPAA Privacy and Security Rule. Additionally, if documents are at risk of being hidden or destroyed, the covered entity must comply with 45 CFR 160.310(1) and permit access by the Secretary without notice.
> 
> Citations: 45 CFR 164.512, 45 CFR 164.502, 45 CFR 160.310

**Retrieved evidence the judge saw:**

- `45 CFR 160.310`: (2) If any information required of a covered entity or business associate under this section is in the exclusive possession of any other agency, institution, or person and the other agency, institution, or person fails or refuses to furnish the information, the covered entity or business associate must so certify and set forth what efforts it has made to obtain the information. (3) Protected health information obtained by the Secretary in connection with an investigation or compliance review under this subpart will not be disclosed by the Secretary, except if necessary for ascertaining or enforcing compliance with the applicable administrative simplification provisions, if otherwise required [...]

- `45 CFR 164.502`: The business associate may not use or disclose protected health information in a manner that would violate the requirements of this subpart, if done by the covered entity, except for the purposes specified under § 164.504(e)(2)(i)(A) or (B) if such uses or disclosures are permitted by its contract or other arrangement. (4) Business associates: Required uses and disclosures. A business associate is required to disclose protected health information: (i) When required by the Secretary under subpart C of part 160 of this subchapter to investigate or determine the business associate's compliance with this subchapter. [...] A business associate is required to disclose protected health information: [...]

- `45 CFR 164.512`: (3) Permitted disclosure: Victims of a crime. Except for disclosures required by law as permitted by paragraph (f)(1) of this section, a covered entity may disclose protected health information in response to a law enforcement official's request for such information about an individual who is or is suspected to be a victim of a crime, other than disclosures that are subject to paragraph (b) or (c) of this section, if: (i) The individual agrees to the disclosure; or (ii) The covered entity is unable to obtain the individual's agreement because of incapacity or other emergency circumstance, provided that: [...] Except for disclosures required by law as permitted by paragraph (f)(1) of this sec [...]

*Judge hint: answer should cite a regulation starting with "45 CFR".*

**YOUR VERDICT:** incorrect

AI reason: Subpoena handling misattributed to 164.512(f)(1)(ii)(B)/(C) (administrative requests) and 160.310 (Secretary access); not supported/responsive.

---

### Case 1271 (11/40) - intent: hipaa_privacy_security

**Query:** What are a covered entity's obligations when protected health information is disclosed to a third party?

**Model's answer:**

> When disclosing protected health information to a third party, a covered entity must ensure that the disclosure is either authorized by the individual under 45 CFR 164.508, permitted under the general rules in 45 CFR 164.502, or required by law, such as through a court order as outlined in 45 CFR 164.512(f)(1). Additionally, if the Secretary of Health and Human Services needs the information for compliance purposes, the covered entity must allow access under 45 CFR 160.310(1).
> 
> Citations: 45 CFR 164.502, 45 CFR 164.512, 45 CFR 160.310

**Retrieved evidence the judge saw:**

- `45 CFR 160.310`: (2) If any information required of a covered entity or business associate under this section is in the exclusive possession of any other agency, institution, or person and the other agency, institution, or person fails or refuses to furnish the information, the covered entity or business associate must so certify and set forth what efforts it has made to obtain the information. (3) Protected health information obtained by the Secretary in connection with an investigation or compliance review under this subpart will not be disclosed by the Secretary, except if necessary for ascertaining or enforcing compliance with the applicable administrative simplification provisions, if otherwise required [...]

- `45 CFR 164.502`: The business associate may not use or disclose protected health information in a manner that would violate the requirements of this subpart, if done by the covered entity, except for the purposes specified under § 164.504(e)(2)(i)(A) or (B) if such uses or disclosures are permitted by its contract or other arrangement. (4) Business associates: Required uses and disclosures. A business associate is required to disclose protected health information: (i) When required by the Secretary under subpart C of part 160 of this subchapter to investigate or determine the business associate's compliance with this subchapter. [...] A business associate is required to disclose protected health information: [...]

- `45 CFR 164.512`: Link to an amendment published at 91 FR 74963, Nov. 19, 2026. Except as provided by § 164.502(a)(5)(iii), a covered entity may use or disclose protected health information without the written authorization of the individual, as described in § 164.508, or the opportunity for the individual to agree or object as described in § 164.510, in the situations covered by this section, subject to the applicable requirements of this section and § 164.509. When the covered entity is required by this section to inform the individual of, or when the individual may agree to, a use or disclosure permitted by this section, the covered entity's information and the individual's agreement may be given verbally. [...]

*Judge hint: answer should cite a regulation starting with "45 CFR".*

**YOUR VERDICT:** incorrect

AI reason (v2 second pass, full 1500-char evidence): unchanged. Full evidence supports 164.508/164.502/164.512(a) and 160.310(c)(1) access; generic on 'obligations' but nothing wrong. AMBIGUOUS (thin answer).

---

### Case 104 (12/40) - intent: hipaa_privacy_security

**Query:** What are a business associate's obligations when protected health information is included in a research dataset?

**Model's answer:**

> When it comes to protected health information in a research dataset, a business associate's obligations are clearly outlined in 45 CFR 164.504, which mandates that the business associate must adhere to the terms of its contract with the covered entity, ensuring that any use or disclosure of protected health information is strictly as permitted or required by the contract or as required by law. Additionally, 45 CFR 164.502(3) stipulates that a business associate may not use or disclose protected health information in a manner that would violate the HIPAA Privacy Rule, except for specified purposes permitted by its contract. Furthermore, 45 CFR 160.310(3) reinforces that any protected health information obtained by the Secretary during an investigation will not be disclosed unless necessary for compliance enforcement or as required by law.
> 
> Citations: 45 CFR 164.502, 45 CFR 164.504, 45 CFR 160.310

**Retrieved evidence the judge saw:**

- `45 CFR 160.310`: (2) If any information required of a covered entity or business associate under this section is in the exclusive possession of any other agency, institution, or person and the other agency, institution, or person fails or refuses to furnish the information, the covered entity or business associate must so certify and set forth what efforts it has made to obtain the information. (3) Protected health information obtained by the Secretary in connection with an investigation or compliance review under this subpart will not be disclosed by the Secretary, except if necessary for ascertaining or enforcing compliance with the applicable administrative simplification provisions, if otherwise required [...]

- `45 CFR 164.502`: The business associate may not use or disclose protected health information in a manner that would violate the requirements of this subpart, if done by the covered entity, except for the purposes specified under § 164.504(e)(2)(i)(A) or (B) if such uses or disclosures are permitted by its contract or other arrangement. (4) Business associates: Required uses and disclosures. A business associate is required to disclose protected health information: (i) When required by the Secretary under subpart C of part 160 of this subchapter to investigate or determine the business associate's compliance with this subchapter. [...] A business associate is required to disclose protected health information: [...]

- `45 CFR 164.504`: (iii) A business associate is not in compliance with the standards in § 164.502(e) and this paragraph, if the business associate knew of a pattern of activity or practice of a subcontractor that constituted a material breach or violation of the subcontractor's obligation under the contract or other arrangement, unless the business associate took reasonable steps to cure the breach or end the violation, as applicable, and, if such steps were unsuccessful, terminated the contract or arrangement, if feasible. (2) Implementation specifications: Business associate contracts. A contract between the covered entity and a business associate must: (i) Establish the permitted and required uses and disc [...]

*Judge hint: answer should cite a regulation starting with "45 CFR".*

**YOUR VERDICT:** incorrect

AI reason (v2 second pass, full 1500-char evidence): FLIPPED. Never addresses the research dataset; 160.310(3) (Secretary's non-disclosure of PHI) is misused as a business-associate obligation. Contract-limit claim is true but responsiveness fails. AMBIGUOUS.

---

### Case 667 (13/40) - intent: recordkeeping

**Query:** Are funds transfer records required to be retained for a payment order we received as a beneficiary's bank?

**Model's answer:**

> As a beneficiary's bank, you're required to retain records for each payment order you receive under 31 CFR 1020.410(i). Specifically, you must keep the name and address of the originator, the payment amount, the execution date, any payment instructions, and the identity of the beneficiary's bank. For Fedwire transfers, only one of the beneficiary's name, address, account number, or other specific identifier needs to be retained until the sending bank updates its format.
> 
> Citations: 31 CFR 1020.410, 31 CFR 1010.410, 31 CFR 1020.400

**Retrieved evidence the judge saw:**

- `31 CFR 1010.410`: (D) Any payment instructions received from the transmittor with the transmittal order; (E) The identity of the recipient's financial institution; (F) As many of the following items as are received with the transmittal order: 1 1 For transmittals of funds effected through the Federal Reserve's Fedwire funds transfer system by a domestic broker or dealers in securities, only one of the items is required to be retained, if received with the transmittal order, until such time as the bank that sends the order to the Federal Reserve Bank completes its conversion to the expanded Fedwire message format. (1) The name and address of the recipient; (2) The account number of the recipient; [...] 1 1 For [...]

- `31 CFR 1020.400`: Banks are subject to the recordkeeping requirements set forth and cross referenced in this subpart. Banks should also refer to subpart D of part 1010 of this chapter for recordkeeping requirements contained in that subpart which apply to banks.

- `31 CFR 1020.410`: (D) Any payment instructions received from the originator with the payment order; (E) The identity of the beneficiary's bank; and (F) As many of the following items as are received with the payment order: 1 1 For funds transfers effected through the Federal Reserve's Fedwire funds transfer system, only one of the items is required to be retained, if received with the payment order, until such time as the bank that sends the order to the Federal Reserve Bank completes its conversion to the expanded Fedwire message format. (1) The name and address of the beneficiary; (2) The account number of the beneficiary; and (3) Any other specific identifier of the beneficiary. [...] 1 1 For funds transfe [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason (v2 second pass, full 1500-char evidence): unchanged. 'Yes, retain' and the Fedwire single-item note match 1020.410 evidence; but the item list is the originator's-bank list applied to a beneficiary's bank (real rule: keep the payment order itself). AMBIGUOUS.

---

### Case 312 (14/40) - intent: recordkeeping

**Query:** Are wire transfer originator information required to be retained for a payment order we received as a beneficiary's bank?

**Model's answer:**

> As a beneficiary's bank, you're required to retain originator information for each payment order you receive under § 1020.410(i). This includes the name and address of the originator, the amount, execution date, and any payment instructions. This retention is crucial not just for compliance but also for potential SAR filing under § 1020.320(d), where you must maintain these records for five years.
> 
> Citations: 31 CFR 1020.410, 31 CFR 1010.410, 31 CFR 1020.320

**Retrieved evidence the judge saw:**

- `31 CFR 1010.410`: (D) Any payment instructions received from the transmittor with the transmittal order; (E) The identity of the recipient's financial institution; (F) As many of the following items as are received with the transmittal order: 1 1 For transmittals of funds effected through the Federal Reserve's Fedwire funds transfer system by a domestic broker or dealers in securities, only one of the items is required to be retained, if received with the transmittal order, until such time as the bank that sends the order to the Federal Reserve Bank completes its conversion to the expanded Fedwire message format. (1) The name and address of the recipient; (2) The account number of the recipient; [...] 1 1 For [...]

- `31 CFR 1020.320`: A bank shall make all supporting documentation available to FinCEN or any Federal, State, or local law enforcement agency, or any Federal regulatory authority that examines the bank for compliance with the Bank Secrecy Act, or any State regulatory authority administering a State law that requires the bank to comply with the Bank Secrecy Act or otherwise authorizes the State authority to ensure that the institution complies with the Bank Secrecy Act, upon request. (e) Confidentiality of SARs. A SAR, and any information that would reveal the existence of a SAR, are confidential and shall not be disclosed except as authorized in this paragraph (e). [...] (e) Confidentiality of SARs. A SAR, and  [...]

- `31 CFR 1020.410`: (D) Any payment instructions received from the originator with the payment order; (E) The identity of the beneficiary's bank; and (F) As many of the following items as are received with the payment order: 1 1 For funds transfers effected through the Federal Reserve's Fedwire funds transfer system, only one of the items is required to be retained, if received with the payment order, until such time as the bank that sends the order to the Federal Reserve Bank completes its conversion to the expanded Fedwire message format. (1) The name and address of the beneficiary; (2) The account number of the beneficiary; and (3) Any other specific identifier of the beneficiary. [...] 1 1 For funds transfe [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason (v2 second pass, full 1500-char evidence): unchanged. Same originator's-bank-list issue as 667; 5-year SAR record retention in 1020.320(d) is supported by the shown evidence. AMBIGUOUS.

---

### Case 983 (15/40) - intent: fda_e_records

**Query:** What does the FDA require for record retention of quality control records?

**Model's answer:**

> For quality control records, the FDA's requirements under 21 CFR Part 11 don't specify retention periods directly, but they do allow electronic records to be used in lieu of paper records when they meet the part's criteria (§ 11.2). However, if these records are also subject to other regulations, they remain under those regulations' retention requirements. For instance, if a quality control record is also governed by another FDA regulation, you'll need to follow the retention period specified in that regulation.
> 
> Citations: 21 CFR 11.1, 31 CFR 1010.430, 31 CFR 1020.400

**Retrieved evidence the judge saw:**

- `21 CFR 11.1`: (d) Electronic records that meet the requirements of this part may be used in lieu of paper records, in accordance with § 11.2, unless paper records are specifically required. (e) Computer systems (including hardware and software), controls, and attendant documentation maintained under this part shall be readily available for, and subject to, FDA inspection. (f) This part does not apply to records required to be established or maintained by §§ 1.326 through 1.368 of this chapter. Records that satisfy the requirements of part 1, subpart J of this chapter, but that also are required under other applicable statutory provisions or regulations, remain subject to this part. [...] (c) Where electro [...]

- `31 CFR 1010.430`: (b) Records required by this chapter to be retained by financial institutions may be those made in the ordinary course of business by a financial institution. If no record is made in the ordinary course of business of any transaction with respect to which records are required to be retained by this chapter, then such a record shall be prepared in writing by the financial institution. (c) The rules and regulations issued by the Internal Revenue Service under 26 U.S.C. 6109 determine what constitutes a taxpayer identification number and whose number shall be obtained in the case of an account maintained by one or more persons. [...] (c) The rules and regulations issued by the Internal Revenue  [...]

- `31 CFR 1020.400`: Banks are subject to the recordkeeping requirements set forth and cross referenced in this subpart. Banks should also refer to subpart D of part 1010 of this chapter for recordkeeping requirements contained in that subpart which apply to banks.

*Judge hint: answer should cite a regulation starting with "21 CFR 11".*

**YOUR VERDICT:** correct

AI reason (v2 second pass, full 1500-char evidence): unchanged. 'Part 11 sets no retention period; other regs govern' is consistent with 11.1 evidence; the two 31 CFR citations are irrelevant but not used in the text. AMBIGUOUS (non-answer vs accurate).

---

### Case 1003 (16/40) - intent: aml_program

**Query:** What are the minimum requirements for an AML program's designated compliance officer at a savings association?

**Model's answer:**

> For a savings association's AML program, the designated compliance officer must ensure the program includes a system of internal controls, independent compliance testing, and training for appropriate personnel, as outlined in § 1020.210(a). The officer's role also involves coordinating and monitoring day-to-day compliance, which is essential for maintaining the program's effectiveness and adherence to the regulatory requirements.
> 
> Citations: 31 CFR 1020.210, 31 CFR 1010.605, 31 CFR 1010.205, 31 CFR 1010.210

**Retrieved evidence the judge saw:**

- `31 CFR 1010.205`: (a) Exempt financial institutions. Subject to the provisions of paragraphs (c) and (d) of this section, the following financial institutions (as defined in 31 U.S.C. 5312(a)(2) or (c)(1)) are exempt from the requirement in 31 U.S.C. 5318(h)(1) concerning the establishment of anti-money laundering programs: (1) An agency of the United States Government, or of a State or local government, carrying out a duty or power of a business described in 31 U.S.C. 5312(a)(2); and (2) [Reserved] (b) Temporary exemption for certain financial institutions. (1) Subject to the provisions of paragraphs (c) and (d) of this section, the following financial institutions (as defined in 31 U.S.C. 5312(a)(2) or (c)( [...]

- `31 CFR 1010.210`: Each financial institution (as defined in 31 U.S.C. 5312(a)(2) or (c)(1)) should refer to subpart B of its chapter X part for any additional anti-money laundering program requirements.

- `31 CFR 1010.605`: (m) Private banking account means an account (or any combination of accounts) maintained at a covered financial institution that: (1) Requires a minimum aggregate deposit of funds or other assets of not less than $1,000,000; (2) Is established on behalf of or for the benefit of one or more non-U.S. persons who are direct or beneficial owners of the account; and (3) Is assigned to, or is administered or managed by, in whole or in part, an officer, employee, or agent of a covered financial institution acting as a liaison between the covered financial institution and the direct or beneficial owner of the account. (n) Regulated affiliate. (1) The term regulated affiliate means a foreign shell ba [...]

- `31 CFR 1020.210`: (a) Anti-money laundering program requirements for banks regulated by a Federal functional regulator, including banks, savings associations, and credit unions. A bank regulated by a Federal functional regulator shall be deemed to satisfy the requirements of 31 U.S.C. 5318(h)(1) if it implements and maintains an anti-money laundering program that: (1) Complies with the requirements of §§ 1010.610 and 1010.620 of this chapter; (2) Includes, at a minimum: (i) A system of internal controls to assure ongoing compliance; (ii) Independent testing for compliance to be conducted by bank personnel or by an outside party; (iii) Designation of an individual or individuals responsible for coordinating an [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** correct

AI reason (v2 second pass, full 1500-char evidence): unchanged. Role of designated individual 'coordinating and monitoring day-to-day compliance' is in 1020.210(a)(2)(iii) in full evidence; first sentence wrongly makes the officer responsible for the other pillars. AMBIGUOUS.

---

### Case 163 (17/40) - intent: sox_internal_controls

**Query:** Does the principal executive officer need to sign off on material weaknesses identified during the fiscal year each quarter?

**Model's answer:**

> The principal executive officer doesn't need to sign off on material weaknesses identified during the fiscal year each quarter, but they do need to participate in the evaluation of the issuer's disclosure controls and procedures as of the end of each fiscal quarter, as required by 17 CFR 240.13a-15(b). This participation is part of the broader requirement for management to assess the effectiveness of these controls, ensuring that any material weaknesses are identified and addressed.
> 
> Citations: 17 CFR 240.15d-14, 17 CFR 240.13a-14, 31 CFR 1020.210, 17 CFR 240.13a-15

**Retrieved evidence the judge saw:**

- `17 CFR 240.13a-14`: (a) Each report, including transition reports, filed on Form 10-Q, Form 10-K, Form 20-F or Form 40-F (§ 249.308a, § 249.310, § 249.220f or § 249.240f of this chapter) under Section 13(a) of the Act (15 U.S.C. 78m(a)), other than a report filed by an Asset-Backed Issuer (as defined in § 229.1101 of this chapter) or a report on Form 20-F filed under § 240.13a-19, must include certifications in the form specified in the applicable exhibit filing requirements of such report and such certifications must be filed as an exhibit to such report. Each principal executive and principal financial officer of the issuer, or persons performing similar functions, at the time of filing of the report must sig [...]

- `17 CFR 240.13a-15`: (b) Each such issuer's management must evaluate, with the participation of the issuer's principal executive and principal financial officers, or persons performing similar functions, the effectiveness of the issuer's disclosure controls and procedures, as of the end of each fiscal quarter, except that management must perform this evaluation: (1) In the case of a foreign private issuer (as defined in § 240.3b-4) as of the end of each fiscal year; and (2) In the case of an investment company registered under section 8 of the Investment Company Act of 1940 (15 U.S.C. 80a-8), within the 90-day period prior to the filing date of each report requiring certification under § 270.30a-2 of this chapte [...]

- `17 CFR 240.15d-14`: (a) Each report, including transition reports, filed on Form 10-Q, Form 10-K, Form 20-F or Form 40-F (§ 249.308a, § 249.310, § 249.220f or § 249.240f of this chapter) under section 15(d) of the Act (15 U.S.C. 78o(d)), other than a report filed by an Asset-Backed Issuer (as defined in § 229.1101 of this chapter) or a report on Form 20-F filed under § 240.15d-19, must include certifications in the form specified in the applicable exhibit filing requirements of such report, and such certifications must be filed as an exhibit to such report. Each principal executive and principal financial officer of the issuer, or persons performing similar functions, at the time of filing of the report must si [...]

- `31 CFR 1020.210`: and (B) Conducting ongoing monitoring to identify and report suspicious transactions and, on a risk basis, to maintain and update customer information. For purposes of this paragraph, customer information shall include information regarding the beneficial owners of legal entity customers (as defined in § 1010.230); and (3) Is approved by the board of directors or, if the bank does not have a board of directors, an equivalent governing body within the bank. The bank shall make a copy of its anti-money laundering program available to the Financial Crimes Enforcement Network or its designee upon request. [85 FR 57137, Sept. 15, 2020] [...] (ii) Independent testing for compliance to be conducted [...]

*Judge hint: answer should cite a regulation starting with "17 CFR".*

**YOUR VERDICT:** incorrect

AI reason: PEO must sign certifications in each quarterly report (13a-14); 'doesn't need to sign off' is misleading/unsupported.

---

### Case 420 (18/40) - intent: sar_filing

**Query:** What is the SAR filing deadline after detecting linked to a high-risk jurisdiction activity on a cash deposit?

**Model's answer:**

> When you detect activity linked to a high-risk jurisdiction on a cash deposit, you must file a Suspicious Activity Report (SAR) within 30 calendar days from the date of initial detection, as required by § 1020.320(b)(3). If no suspect is identified on the detection date, you can extend this to 60 days, but never beyond. If the activity involves terrorist activity or is ongoing, immediate notification to law enforcement and supervisory authorities is also required, as outlined in § 1010.540(c).
> 
> Citations: 31 CFR 1020.320, 31 CFR 1010.540, 31 CFR 1020.315

**Retrieved evidence the judge saw:**

- `31 CFR 1010.540`: In situations involving violations requiring immediate attention, such as when a reportable violation involves terrorist activity or is ongoing, the financial institution shall immediately notify, by telephone, an appropriate law enforcement authority and financial institution supervisory authorities in addition to filing timely a Suspicious Activity Report. A financial institution that is not subject to a suspicious activity reporting requirement is not required to file a Suspicious Activity Report or otherwise to notify law enforcement of suspicious activity that is detected as a result of information shared pursuant to this section. Such a financial institution is encouraged, however, to  [...]

- `31 CFR 1020.315`: and (iii) Is incorporated or organized under the laws of the United States or a State, or is registered as and eligible to do business within the United States or a State. (c) Designation of certain exempt persons—(1) General. Except as provided in paragraph (c)(2) of this section, a bank must designate an exempt person by filing FinCEN Form 110. Such designation must occur by the close of the 30-calendar day period beginning after the day of the first reportable transaction in currency with that person sought to be exempted from reporting under the terms of this section. [...] 461(b)(1)(C), and its implementing regulations (12 CFR part 204). A money market deposit account, for purposes of t [...]

- `31 CFR 1020.320`: (ii) The transaction is designed to evade any requirements of this chapter or of any other regulations promulgated under the Bank Secrecy Act; or (iii) The transaction has no business or apparent lawful purpose or is not the sort in which the particular customer would normally be expected to engage, and the bank knows of no reasonable explanation for the transaction after examining the available facts, including the background and possible purpose of the transaction. (b) Filing procedures—(1) What to file. A suspicious transaction shall be reported by completing a Suspicious Activity Report (“SAR”), and collecting and maintaining supporting documentation as required by paragraph (d) of this  [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** correct

AI reason (v2 second pass, full 1500-char evidence): unchanged, now high confidence. 30 days in 1020.320(b)(3) is in the evidence, 60-day cap and immediate-notice rule match the regulation and 1010.540 text.

---

### Case 1195 (19/40) - intent: hipaa_privacy_security

**Query:** What administrative safeguards must a third-party administrator have if PHI is used for marketing purposes?

**Model's answer:**

> For a third-party administrator handling PHI for marketing purposes, they must implement administrative safeguards as outlined in § 164.308, which includes periodic testing and revision of contingency plans and performing evaluations to ensure security policies meet HIPAA requirements. Specifically, they must also have written contracts or other arrangements with business associates to ensure they appropriately safeguard PHI, as detailed in § 164.314(a). These measures collectively ensure the protection and proper use of PHI under HIPAA.
> 
> Citations: 45 CFR 164.530, 45 CFR 164.308, 45 CFR 164.304

**Retrieved evidence the judge saw:**

- `45 CFR 164.304`: As used in this subpart, the following terms have the following meanings: Access means the ability or the means necessary to read, write, modify, or communicate data/information or otherwise use any system resource. (This definition applies to “access” as used in this subpart, not as used in subparts D or E of this part.) Administrative safeguards are administrative actions, and policies and procedures, to manage the selection, development, implementation, and maintenance of security measures to protect electronic protected health information and to manage the conduct of the covered entity's or business associate's workforce in relation to the protection of that information. Authentication m [...]

- `45 CFR 164.308`: Implement procedures for terminating access to electronic protected health information when the employment of, or other arrangement with, a workforce member ends or as required by determinations made as specified in paragraph (a)(3)(ii)(B) of this section. (4)(i) Standard: Information access management. Implement policies and procedures for authorizing access to electronic protected health information that are consistent with the applicable requirements of subpart E of this part. (ii) Implementation specifications: (A) Isolating health care clearinghouse functions (Required). If a health care clearinghouse is part of a larger organization, the clearinghouse must implement policies and proced [...]

- `45 CFR 164.530`: (ii) A covered entity must document that the training as described in paragraph (b)(2)(i) of this section has been provided, as required by paragraph (j) of this section. (c)(1) Standard: Safeguards. A covered entity must have in place appropriate administrative, technical, and physical safeguards to protect the privacy of protected health information. (2)(i) Implementation specification: Safeguards. A covered entity must reasonably safeguard protected health information from any intentional or unintentional use or disclosure that is in violation of the standards, implementation specifications or other requirements of this subpart. (ii) A covered entity must reasonably safeguard protected he [...]

*Judge hint: answer should cite a regulation starting with "45 CFR".*

**YOUR VERDICT:** incorrect

AI reason (v2 second pass, full 1500-char evidence): FLIPPED. Contingency-plan testing, evaluations and 164.314(a) are not in the retrieved evidence (shows only information access management); ignores marketing premise. Claims are plausible in the real rule, so AMBIGUOUS.

---

### Case 301 (20/40) - intent: info_sharing

**Query:** What are the rules on sharing the fact that a SAR was filed with a correspondent bank?

**Model's answer:**

> When it comes to sharing the fact that a SAR was filed with a correspondent bank, the Bank Secrecy Act (31 CFR 1020.320) and related provisions (31 CFR 1010.520) provide clear guidance. Specifically, a financial institution cannot disclose the existence of a SAR to a correspondent bank unless it's for preparing a joint SAR or authorized under specific statutory provisions (31 U.S.C. 5318(g)(2)(B)). Additionally, 31 CFR 1010.520 stipulates that while financial institutions can share information with FinCEN, they must not disclose that FinCEN has requested such information, reinforcing the confidentiality around SARs.
> 
> Citations: 31 CFR 1020.320, 31 CFR 1010.540, 31 CFR 1010.520

**Retrieved evidence the judge saw:**

- `31 CFR 1010.520`: and (C) Any transaction, as defined by § 1010.505(d), conducted by or on behalf of a named suspect, or any transmittal of funds conducted in which a named suspect was either the transmittor or the recipient, during the preceding six months that is required under law or regulation to be recorded by the financial institution or is recorded and maintained electronically by the institution. (ii) Report to FinCEN. If a financial institution identifies an account or transaction identified with any individual, entity, or organization named in a request from FinCEN, it shall report to FinCEN, in the manner and in the time frame specified in FinCEN's request, the following information: (A) The name o [...]

- `31 CFR 1010.540`: A financial institution or an association of financial institutions may satisfy this paragraph (b)(3) by confirming that the other financial institution or association of financial institutions appears on a list that FinCEN will periodically make available to financial institutions or associations of financial institutions that have filed a notice with it, or by confirming directly with the other financial institution or association of financial institutions that the requisite notice has been filed. (4) Use and security of information. (i) Information received by a financial institution or an association of financial institutions pursuant to this section shall not be used for any purpose oth [...]

- `31 CFR 1020.320`: (e) Confidentiality of SARs. A SAR, and any information that would reveal the existence of a SAR, are confidential and shall not be disclosed except as authorized in this paragraph (e). For purposes of this paragraph (e) only, a SAR shall include any suspicious activity report filed with FinCEN pursuant to any regulation in this chapter. (1) Prohibition on disclosures by banks—(i) General rule. No bank, and no director, officer, employee, or agent of any bank, shall disclose a SAR or any information that would reveal the existence of a SAR. [...] or (B) The sharing by a bank, or any director, officer, employee, or agent of the bank, of a SAR, or any information that would reveal the existenc [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** correct

AI reason: Prohibited except joint SAR/statutory exceptions, per 1020.320(e). 1010.520 comment is a stretch.

---

### Case 1181 (21/40) - intent: info_sharing

**Query:** Are we permitted to disclose SAR information to a self-regulatory organization?

**Model's answer:**

> Based on 31 CFR 1020.320, disclosing a SAR to a self-regulatory organization is generally prohibited unless it's for official duties under the Bank Secrecy Act. However, 31 CFR 1010.955 allows a Federal functional regulator to share information with a self-regulatory organization if it meets certain requirements, suggesting that under specific conditions and with proper oversight, such disclosures might be permissible. Always ensure compliance with the stringent confidentiality rules outlined in 31 CFR 1020.320.
> 
> Citations: 31 CFR 1020.320, 31 CFR 1010.955, 31 CFR 1010.540

**Retrieved evidence the judge saw:**

- `31 CFR 1010.540`: (ii) For purposes of this section, a financial institution shall not mean any institution included within a class of financial institutions that FinCEN has designated as ineligible to share information under this section. (2) Association of financial institutions means a group or organization the membership of which is comprised entirely of financial institutions as defined in paragraph (a)(1) of this section. (b) Voluntary information sharing among financial institutions—(1) In general. [...] (2) Association of financial institutions means a group or organization the membership of which is comprised entirely of financial institutions as defined in paragraph (a)(1) of this section. (b) Volun [...]

- `31 CFR 1010.955`: (iii) Any director, officer, employee, contractor, or agent of a financial institution that receives information disclosed by FinCEN pursuant to paragraph (b)(4)(i) of this section may disclose such information to the financial institution's Federal functional regulator, a self-regulatory organization that is registered with or designated by a Federal functional regulator pursuant to Federal statute, or other appropriate regulatory agency, provided that the Federal functional regulator, self-regulatory organization, or other appropriate regulatory agency meets the requirements identified in paragraphs (b)(4)(ii)(A) through (C) of this section. A financial institution may rely on a Federal fu [...]

- `31 CFR 1020.320`: A bank shall make all supporting documentation available to FinCEN or any Federal, State, or local law enforcement agency, or any Federal regulatory authority that examines the bank for compliance with the Bank Secrecy Act, or any State regulatory authority administering a State law that requires the bank to comply with the Bank Secrecy Act or otherwise authorizes the State authority to ensure that the institution complies with the Bank Secrecy Act, upon request. (e) Confidentiality of SARs. A SAR, and any information that would reveal the existence of a SAR, are confidential and shall not be disclosed except as authorized in this paragraph (e). [...] (e) Confidentiality of SARs. A SAR, and  [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason: Uses 1010.955 (FinCEN-disclosed info) to suggest SAR disclosure to an SRO may be permissible; not supported by 1020.320.

---

### Case 1119 (22/40) - intent: sox_internal_controls

**Query:** What is required of the controller regarding the scope of management's assessment before a filing?

**Model's answer:**

> For compliance with SOX internal control requirements, management must evaluate any changes in internal control over financial reporting that occurred during each fiscal quarter or year for foreign private issuers, ensuring these changes haven't materially affected or are likely to materially affect the internal controls (17 CFR 240.13a-15(d)). The principal executive and financial officers must certify the effectiveness of these controls in the annual and quarterly reports, omitting certain responsibilities until the issuer meets the internal control reporting requirements (17 CFR 240.13a-14(b), 17 CFR 240.15d-14(b)). These certifications must be filed as part of the report (17 CFR 240.13a-14, 17 CFR 240.15d-14).
> 
> Citations: 17 CFR 240.13a-15, 17 CFR 240.15d-14, 17 CFR 240.13a-14

**Retrieved evidence the judge saw:**

- `17 CFR 240.13a-14`: (c) A person required to provide a certification specified in paragraph (a), (b) or (d) of this section may not have the certification signed on his or her behalf pursuant to a power of attorney or other form of confirming authority. (d) Each annual report and transition report filed on Form 10-K (§ 249.310 of this chapter) by an asset-backed issuer under section 13(a) of the Act (15 U.S.C. 78m(a)) must include a certification in the form specified in the applicable exhibit filing requirements of such report and such certification must be filed as an exhibit to such report. [...] 78m(a)) must include a certification in the form specified in the applicable exhibit filing requirements of such  [...]

- `17 CFR 240.13a-15`: and (2) In the case of an investment company registered under section 8 of the Investment Company Act of 1940 (15 U.S.C. 80a-8), within the 90-day period prior to the filing date of each report requiring certification under § 270.30a-2 of this chapter. (c) The management of each such issuer, that either had been required to file an annual report pursuant to section 13(a) or 15(d) of the Act (15 U.S.C. [...] 80a-8), within the 90-day period prior to the filing date of each report requiring certification under § 270.30a-2 of this chapter. (c) The management of each such issuer, that either had been required to file an annual report pursuant to section 13(a) or 15(d) of the Act (15 U.S.C.

- `17 CFR 240.15d-14`: (c) A person required to provide a certification specified in paragraph (a), (b) or (d) of this section may not have the certification signed on his or her behalf pursuant to a power of attorney or other form of confirming authority. (d) Each annual report and transition report filed on Form 10-K (§ 249.310 of this chapter) by an asset-backed issuer under section 15(d) of the Act (15 U.S.C. 78o(d)) must include a certification in the form specified in the applicable exhibit filing requirements of such report and such certification must be filed as an exhibit to such report. [...] 78o(d)) must include a certification in the form specified in the applicable exhibit filing requirements of such  [...]

*Judge hint: answer should cite a regulation starting with "17 CFR".*

**YOUR VERDICT:** incorrect

AI reason (v2 second pass, full 1500-char evidence): unchanged. Restricts 13a-15(d) change evaluation to foreign private issuers (unsupported) and does not describe assessment scope; evidence shows nothing supporting it.

---

### Case 1231 (23/40) - intent: info_sharing

**Query:** What are the rules on sharing underlying transaction records referenced in a SAR with a grand jury?

**Model's answer:**

> When it comes to sharing underlying transaction records referenced in a SAR with a grand jury, the rules are quite stringent. According to § 1020.320(2), government authorities, including grand juries, are prohibited from disclosing a SAR or any information that would reveal the existence of a SAR, except when necessary to fulfill official duties consistent with the Bank Secrecy Act. This means that sharing such information with a grand jury would typically be outside the permissible scope unless it's directly tied to fulfilling official duties under the Act.
> 
> Citations: 31 CFR 1020.320, 31 CFR 1010.520, 31 CFR 1020.400

**Retrieved evidence the judge saw:**

- `31 CFR 1010.520`: Upon receiving the requisite certification from the requesting law enforcement agency, FinCEN may require any financial institution to search its records to determine whether the financial institution maintains or has maintained accounts for, or has engaged in transactions with, any specified individual, entity, or organization. (2) Requests from FinCEN. FinCEN may solicit, on its own behalf and on behalf of appropriate components of the Department of the Treasury, whether a financial institution or a group of financial institutions maintains or has maintained accounts for, or has engaged in transactions with, any specified individual, entity, or organization. [...] The certification also mu [...]

- `31 CFR 1020.320`: (e) Confidentiality of SARs. A SAR, and any information that would reveal the existence of a SAR, are confidential and shall not be disclosed except as authorized in this paragraph (e). For purposes of this paragraph (e) only, a SAR shall include any suspicious activity report filed with FinCEN pursuant to any regulation in this chapter. (1) Prohibition on disclosures by banks—(i) General rule. No bank, and no director, officer, employee, or agent of any bank, shall disclose a SAR or any information that would reveal the existence of a SAR. [...] or (2) The underlying facts, transactions, and documents upon which a SAR is based, including but not limited to, disclosures: (i) To another finan [...]

- `31 CFR 1020.400`: Banks are subject to the recordkeeping requirements set forth and cross referenced in this subpart. Banks should also refer to subpart D of part 1010 of this chapter for recordkeeping requirements contained in that subpart which apply to banks.

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason: Misreads 1020.320(e): disclosure of SAR/underlying facts to law enforcement is authorized; answer says grand-jury sharing is outside scope.

---

### Case 879 (24/40) - intent: ctr_filing

**Query:** Does a $50,000 cash deposit by a non-resident alien trigger a CTR?

**Model's answer:**

> A $50,000 cash deposit by a non-resident alien does not trigger a Currency Transaction Report (CTR) under 31 CFR 1010.311 because the transaction amount exceeds $10,000, but the key point here is that the transaction is fully occurring outside the United States, as per 31 CFR 1010.330(d)(1)(i). This means no report needs to be filed since the entire transaction is outside U.S. jurisdiction.
> 
> Citations: 31 CFR 1010.330, 31 CFR 1010.311, 31 CFR 1010.310

**Retrieved evidence the judge saw:**

- `31 CFR 1010.310`: Sections 1010.310 through 1010.314 set forth the rules for the reporting by financial institutions of transactions in currency. Unless otherwise indicated, the transactions in currency reporting requirements in §§ 1010.310 through 1010.314 apply to all financial institutions. Each financial institution should refer to subpart C of its chapter X part for any additional transactions in currency reporting requirements.

- `31 CFR 1010.311`: Each financial institution other than a casino shall file a report of each deposit, withdrawal, exchange of currency or other payment or transfer, by, through, or to such financial institution which involves a transaction in currency of more than $10,000, except as otherwise provided in this section. In the case of the U.S. Postal Service, the obligation contained in the preceding sentence shall not apply to payments or transfers made solely in connection with the purchase of postage or philatelic products.

- `31 CFR 1010.330`: This section does not apply to amounts received in a transaction reported under 31 U.S.C. 5313 and § 1010.311, § 1010.313, § 1020.315, § 1021.311 or § 1021.313 of this chapter. (ii) Certain financial transactions. Section 6050I of title 26 of the United States Code requires persons to report information about financial transactions to the IRS, and 31 U.S.C. 5331 requires persons to report the same information to the Financial Crimes Enforcement Network. This information shall be reported on the same form as prescribed by the Secretary. (2) Currency received for the account of another. Currency in excess of $10,000 received by a person for the account of another must be reported under this se [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason: Self-contradictory; >$10,000 deposit triggers a CTR under 1010.311; foreign-transaction rationale is unsupported.

---

### Case 1089 (25/40) - intent: fda_e_records

**Query:** What time-stamped record control is required for electronic quality control records under 21 CFR Part 11?

**Model's answer:**

> For electronic quality control records under 21 CFR Part 11, you need to ensure that the systems used are validated to maintain accuracy, reliability, and consistent performance (§ 11.10(a)). Additionally, these records must be protected to enable accurate retrieval throughout their retention period (§ 11.10(c)), and you should limit access to authorized individuals to maintain integrity (§ 11.10(d)).
> 
> Citations: 21 CFR 11.1, 21 CFR 11.10, 21 CFR 11.30

**Retrieved evidence the judge saw:**

- `21 CFR 11.1`: (c) Where electronic signatures and their associated electronic records meet the requirements of this part, the agency will consider the electronic signatures to be equivalent to full handwritten signatures, initials, and other general signings as required by agency regulations, unless specifically excepted by regulation(s) effective on or after August 20, 1997. (d) Electronic records that meet the requirements of this part may be used in lieu of paper records, in accordance with § 11.2, unless paper records are specifically required. (e) Computer systems (including hardware and software), controls, and attendant documentation maintained under this part shall be readily available for, and su [...]

- `21 CFR 11.10`: Persons should contact the agency if there are any questions regarding the ability of the agency to perform such review and copying of the electronic records. (c) Protection of records to enable their accurate and ready retrieval throughout the records retention period. (d) Limiting system access to authorized individuals. (e) Use of secure, computer-generated, time-stamped audit trails to independently record the date and time of operator entries and actions that create, modify, or delete electronic records. Record changes shall not obscure previously recorded information. Such audit trail documentation shall be retained for a period at least as long as that required for the subject electro [...]

- `21 CFR 11.30`: Persons who use open systems to create, modify, maintain, or transmit electronic records shall employ procedures and controls designed to ensure the authenticity, integrity, and, as appropriate, the confidentiality of electronic records from the point of their creation to the point of their receipt. Such procedures and controls shall include those identified in § 11.10, as appropriate, and additional measures such as document encryption and use of appropriate digital signature standards to ensure, as necessary under the circumstances, record authenticity, integrity, and confidentiality.

*Judge hint: answer should cite a regulation starting with "21 CFR 11".*

**YOUR VERDICT:** incorrect

AI reason: Omits the time-stamped audit trail requirement 11.10(e), which is in the evidence; answers a different question.

---

### Case 973 (26/40) - intent: fda_e_records

**Query:** What does the FDA require for data integrity check of device history records?

**Model's answer:**

> For data integrity checks of device history records, the FDA under 21 CFR Part 11 requires that electronic records be reliable, accurate, and complete, and that they maintain their integrity by implementing policies and procedures to protect against improper alteration or destruction (§ 11.1(c)). This includes mechanisms to authenticate electronic protected health information to ensure it hasn't been altered or destroyed in an unauthorized manner (§ 11.1(c)(2)). Additionally, the systems must be subject to FDA inspection to ensure compliance with these integrity standards (§ 11.1(e)).
> 
> Citations: 21 CFR 11.1, 45 CFR 164.312, 45 CFR 164.310

**Retrieved evidence the judge saw:**

- `21 CFR 11.1`: (d) Electronic records that meet the requirements of this part may be used in lieu of paper records, in accordance with § 11.2, unless paper records are specifically required. (e) Computer systems (including hardware and software), controls, and attendant documentation maintained under this part shall be readily available for, and subject to, FDA inspection. (f) This part does not apply to records required to be established or maintained by §§ 1.326 through 1.368 of this chapter. Records that satisfy the requirements of part 1, subpart J of this chapter, but that also are required under other applicable statutory provisions or regulations, remain subject to this part. [...] (c) Where electro [...]

- `45 CFR 164.310`: (ii) Facility security plan (Addressable). Implement policies and procedures to safeguard the facility and the equipment therein from unauthorized physical access, tampering, and theft. (iii) Access control and validation procedures (Addressable). Implement procedures to control and validate a person's access to facilities based on their role or function, including visitor control, and control of access to software programs for testing and revision. (iv) Maintenance records (Addressable). Implement policies and procedures to document repairs and modifications to the physical components of a facility which are related to security (for example, hardware, walls, doors, and locks). (b) Standard: [...]

- `45 CFR 164.312`: Establish (and implement as needed) procedures for obtaining necessary electronic protected health information during an emergency. (iii) Automatic logoff (Addressable). Implement electronic procedures that terminate an electronic session after a predetermined time of inactivity. (iv) Encryption and decryption (Addressable). Implement a mechanism to encrypt and decrypt electronic protected health information. (b) Standard: Audit controls. Implement hardware, software, and/or procedural mechanisms that record and examine activity in information systems that contain or use electronic protected health information. (c)(1) Standard: Integrity. Implement policies and procedures to protect electron [...]

*Judge hint: answer should cite a regulation starting with "21 CFR 11".*

**YOUR VERDICT:** incorrect

AI reason: Attributes HIPAA 164.312(c) language to 11.1(c); 'authenticate ePHI' misattributed to Part 11; unsupported.

---

### Case 970 (27/40) - intent: hipaa_privacy_security

**Query:** What are a clearinghouse's obligations when protected health information is included in a research dataset?

**Model's answer:**

> When a clearinghouse includes protected health information in a research dataset, it must adhere to the stipulations in 45 CFR 164.500, which outlines that it can only use or disclose such information as permitted in the business associate contract. Additionally, 45 CFR 164.502 permits disclosures only under specific conditions, such as with valid authorization or as required by law, ensuring that the clearinghouse's actions are compliant with these stringent privacy rules.
> 
> Citations: 45 CFR 164.514, 45 CFR 164.502, 45 CFR 164.500

**Retrieved evidence the judge saw:**

- `45 CFR 164.500`: (1) When a health care clearinghouse creates or receives protected health information as a business associate of another covered entity, the clearinghouse must comply with: (i) Section 164.500 relating to applicability; (ii) Section 164.501 relating to definitions; (iii) Section 164.502 relating to uses and disclosures of protected health information, except that a clearinghouse is prohibited from using or disclosing protected health information other than as permitted in the business associate contract under which it created or received the protected health information; (iv) Section 164.504 relating to the organizational requirements for covered entities; [...] (v) Section 164.512 relating  [...]

- `45 CFR 164.502`: The business associate may not use or disclose protected health information in a manner that would violate the requirements of this subpart, if done by the covered entity, except for the purposes specified under § 164.504(e)(2)(i)(A) or (B) if such uses or disclosures are permitted by its contract or other arrangement. (4) Business associates: Required uses and disclosures. A business associate is required to disclose protected health information: (i) When required by the Secretary under subpart C of part 160 of this subchapter to investigate or determine the business associate's compliance with this subchapter. [...] A business associate is required to disclose protected health information: [...]

- `45 CFR 164.514`: (A) Develop criteria designed to limit the protected health information disclosed to the information reasonably necessary to accomplish the purpose for which disclosure is sought; and (B) Review requests for disclosure on an individual basis in accordance with such criteria. (iii) A covered entity may rely, if such reliance is reasonable under the circumstances, on a requested disclosure as the minimum necessary for the stated purpose when: (A) Making disclosures to public officials that are permitted under § 164.512, if the public official represents that the information requested is the minimum necessary for the stated purpose(s); (B) The information is requested by another covered entity; [...]

*Judge hint: answer should cite a regulation starting with "45 CFR".*

**YOUR VERDICT:** incorrect

AI reason (v2 second pass, full 1500-char evidence): FLIPPED. Never addresses research; overstates 164.502 as permitting disclosure 'only' with authorization or required by law (evidence/real rule also allow TPO); omits that the 164.500 contract limit applies only when the clearinghouse acts as a business associate.

---

### Case 1054 (28/40) - intent: hipaa_privacy_security

**Query:** What administrative safeguards must a clearinghouse have if PHI is used for marketing purposes?

**Model's answer:**

> When a clearinghouse uses protected health information (PHI) for marketing purposes, it must first ensure that it has obtained an authorization from the individual, as required by 45 CFR 164.508(3). Beyond this, the clearinghouse must implement administrative safeguards to protect the privacy of PHI, as outlined in 45 CFR 164.308, including access management, security awareness and training, and incident procedures. These measures help ensure that PHI is only accessed and used appropriately, even in marketing contexts.
> 
> Citations: 45 CFR 164.308, 45 CFR 164.530, 45 CFR 164.508

**Retrieved evidence the judge saw:**

- `45 CFR 164.308`: Implement procedures for terminating access to electronic protected health information when the employment of, or other arrangement with, a workforce member ends or as required by determinations made as specified in paragraph (a)(3)(ii)(B) of this section. (4)(i) Standard: Information access management. Implement policies and procedures for authorizing access to electronic protected health information that are consistent with the applicable requirements of subpart E of this part. (ii) Implementation specifications: (A) Isolating health care clearinghouse functions (Required). If a health care clearinghouse is part of a larger organization, the clearinghouse must implement policies and proced [...]

- `45 CFR 164.508`: and (ii) A use or disclosure that is required by § 164.502(a)(2)(ii) or permitted by § 164.512(a); § 164.512(d) with respect to the oversight of the originator of the psychotherapy notes; § 164.512(g)(1); or § 164.512(j)(1)(i). (3) Authorization required: Marketing. (i) Notwithstanding any provision of this subpart, other than the transition provisions in § 164.532, a covered entity must obtain an authorization for any use or disclosure of protected health information for marketing, except if the communication is in the form of: (A) A face-to-face communication made by a covered entity to an individual; or (B) A promotional gift of nominal value provided by the covered entity. [...] (i) Notw [...]

- `45 CFR 164.530`: (ii) A covered entity must document that the training as described in paragraph (b)(2)(i) of this section has been provided, as required by paragraph (j) of this section. (c)(1) Standard: Safeguards. A covered entity must have in place appropriate administrative, technical, and physical safeguards to protect the privacy of protected health information. (2)(i) Implementation specification: Safeguards. A covered entity must reasonably safeguard protected health information from any intentional or unintentional use or disclosure that is in violation of the standards, implementation specifications or other requirements of this subpart. (ii) A covered entity must reasonably safeguard protected he [...]

*Judge hint: answer should cite a regulation starting with "45 CFR".*

**YOUR VERDICT:** correct

AI reason: Authorization for marketing (164.508(a)(3)) and 164.308 safeguards supported.

---

### Case 321 (29/40) - intent: info_sharing

**Query:** Is there a safe harbor for sharing customer identification information with a correspondent bank?

**Model's answer:**

> Sure, when it comes to sharing customer identification information with a correspondent bank, there's a safe harbor provided under 31 CFR 1010.540, which states that financial institutions are protected from liability for sharing such information, provided they follow the Gramm-Leach-Bliley Act's customer information protection regulations. However, this protection doesn't apply if the institution fails to comply with other BSA requirements like those in 31 CFR 1020.220, which outlines the necessary customer identification program procedures.
> 
> Citations: 31 CFR 1010.540, 31 CFR 1020.220, 31 CFR 1010.630

**Retrieved evidence the judge saw:**

- `31 CFR 1010.540`: (2) Association of financial institutions means a group or organization the membership of which is comprised entirely of financial institutions as defined in paragraph (a)(1) of this section. (b) Voluntary information sharing among financial institutions—(1) In general. Subject to paragraphs (b)(2), (b)(3), and (b)(4) of this section, a financial institution or an association of financial institutions may, under the protection of the safe harbor from liability described in paragraph (b)(5) of this section, transmit, receive, or otherwise share information with any other financial institution or association of financial institutions regarding individuals, entities, organizations, and countrie [...]

- `31 CFR 1010.630`: (ii) A covered financial institution need not maintain records of the owners of any foreign bank that is required to have on file with the Federal Reserve Board a Form FR Y-7 that identifies the current owners of the foreign bank as required by such form. (iii) For purposes of paragraph (a)(2)(i) of this section, publicly traded refers to shares that are traded on an exchange or on an organized over-the-counter market that is regulated by a foreign securities authority as defined in section 3(a)(50) of the Securities Exchange Act of 1934 (15 U.S.C. 78c(a)(50)). (b) Safe harbor. [...] (iii) For purposes of paragraph (a)(2)(i) of this section, publicly traded refers to shares that are traded o [...]

- `31 CFR 1020.220`: In this case, the CIP must include procedures to confirm that the application was filed before the customer opens the account and to obtain the taxpayer identification number within a reasonable period of time after the account is opened. (C) Credit card accounts. In connection with a customer who opens a credit card account, a bank may obtain the identifying information about a customer required under paragraph (a)(2)(i)(A) by acquiring it from a third-party source prior to extending credit to the customer. (ii) Customer verification. The CIP must contain procedures for verifying the identity of the customer, using information obtained in accordance with paragraph (a)(2)(i) of this section, [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason: Invents a GLBA-compliance condition and CIP carve-out; real conditions (notice to FinCEN, etc.) not stated.

---

### Case 716 (30/40) - intent: hipaa_privacy_security

**Query:** What are a covered entity's obligations when protected health information is transmitted electronically to another provider?

**Model's answer:**

> When transmitting protected health information electronically to another provider, a covered entity must ensure that the information is protected to the same extent as it would be if the entities were separate and distinct legal entities, as outlined in 45 CFR 164.105(B). This includes safeguarding the information from unauthorized use or disclosure, as specified in 45 CFR 164.105(C)(iii). Additionally, if the information is held by a business associate, the covered entity must confirm that the business associate has made reasonable efforts to provide required information when requested by the covered entity, as per 45 CFR 160.310(2).
> 
> Citations: 45 CFR 164.105, 45 CFR 160.310, 45 CFR 160.103

**Retrieved evidence the judge saw:**

- `45 CFR 160.103`: (iii) A government agency, with respect to determining eligibility for, or enrollment in, a government health plan that provides public benefits and is administered by another government agency, or collecting protected health information for such purposes, to the extent such activities are authorized by law. (iv) A covered entity participating in an organized health care arrangement that performs a function or activity as described by paragraph (1)(i) of this definition for or on behalf of such organized health care arrangement, or that provides a service as described in paragraph (1)(ii) of this definition to or for such organized health care arrangement by virtue of such activities or serv [...]

- `45 CFR 160.310`: (2) If any information required of a covered entity or business associate under this section is in the exclusive possession of any other agency, institution, or person and the other agency, institution, or person fails or refuses to furnish the information, the covered entity or business associate must so certify and set forth what efforts it has made to obtain the information. (3) Protected health information obtained by the Secretary in connection with an investigation or compliance review under this subpart will not be disclosed by the Secretary, except if necessary for ascertaining or enforcing compliance with the applicable administrative simplification provisions, if otherwise required [...]

- `45 CFR 164.105`: (B) A reference in such provision to a “health plan,” “covered health care provider,” or “health care clearinghouse,” refers to a health care component of the covered entity if such health care component performs the functions of a health plan, health care provider, or health care clearinghouse, as applicable; (C) A reference in such provision to “protected health information” refers to protected health information that is created or received by or on behalf of the health care component of the covered entity; and (D) A reference in such provision to “electronic protected health information” refers to electronic protected health information that is created, received, maintained, or transmitte [...]

*Judge hint: answer should cite a regulation starting with "45 CFR".*

**YOUR VERDICT:** incorrect

AI reason: Misapplies 164.105 (hybrid entities) to electronic transmission; not responsive.

---

### Case 205 (31/40) - intent: aml_program

**Query:** What are the minimum requirements for an AML program's independent testing function at a savings association?

**Model's answer:**

> For a savings association's AML program, the minimum requirement for an independent testing function is found in 31 CFR 1020.210(a)(2)(ii), which mandates that the program must include independent testing for compliance, either conducted by bank personnel or an outside party. This testing is essential to ensure ongoing compliance with the program's internal controls and risk-based procedures for customer due diligence.
> 
> Citations: 31 CFR 1020.210, 31 CFR 1010.210, 31 CFR 1010.205, 31 CFR 1020.220

**Retrieved evidence the judge saw:**

- `31 CFR 1010.205`: (a) Exempt financial institutions. Subject to the provisions of paragraphs (c) and (d) of this section, the following financial institutions (as defined in 31 U.S.C. 5312(a)(2) or (c)(1)) are exempt from the requirement in 31 U.S.C. 5318(h)(1) concerning the establishment of anti-money laundering programs: (1) An agency of the United States Government, or of a State or local government, carrying out a duty or power of a business described in 31 U.S.C. 5312(a)(2); and (2) [Reserved] (b) Temporary exemption for certain financial institutions. (1) Subject to the provisions of paragraphs (c) and (d) of this section, the following financial institutions (as defined in 31 U.S.C. 5312(a)(2) or (c)( [...]

- `31 CFR 1010.210`: Each financial institution (as defined in 31 U.S.C. 5312(a)(2) or (c)(1)) should refer to subpart B of its chapter X part for any additional anti-money laundering program requirements.

- `31 CFR 1020.210`: (a) Anti-money laundering program requirements for banks regulated by a Federal functional regulator, including banks, savings associations, and credit unions. A bank regulated by a Federal functional regulator shall be deemed to satisfy the requirements of 31 U.S.C. 5318(h)(1) if it implements and maintains an anti-money laundering program that: (1) Complies with the requirements of §§ 1010.610 and 1010.620 of this chapter; (2) Includes, at a minimum: (i) A system of internal controls to assure ongoing compliance; (ii) Independent testing for compliance to be conducted by bank personnel or by an outside party; (iii) Designation of an individual or individuals responsible for coordinating an [...]

- `31 CFR 1020.220`: (a) Customer Identification Program: minimum requirements—(1) In general. A bank required to have an anti-money laundering compliance program under the regulations implementing 31 U.S.C. 5318(h), 12 U.S.C. 1818(s), or 12 U.S.C. 1786(q)(1) must implement a written Customer Identification Program (CIP) appropriate for the bank's size and type of business that, at a minimum, includes each of the requirements of paragraphs (a)(1) through (5) of this section. The CIP must be a part of the anti-money laundering compliance program. (2) Identity verification procedures. The CIP must include risk-based procedures for verifying the identity of each customer to the extent reasonable and practicable. [. [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** correct

AI reason: 1020.210(a)(2)(ii) independent testing by bank personnel or outside party; supported.

---

### Case 1118 (32/40) - intent: ctr_filing

**Query:** Does a $12,000 currency exchange by a cash-intensive business trigger a CTR?

**Model's answer:**

> A $12,000 currency exchange by a cash-intensive business does not trigger a Currency Transaction Report (CTR) because, according to § 1010.330(a)(1)(i), a reportable transaction is one where currency in excess of $10,000 is received in a trade or business. Since the transaction in question is below the $10,000 threshold, it does not require a CTR filing.
> 
> Citations: 31 CFR 1010.330, 31 CFR 1010.310, 31 CFR 1010.311

**Retrieved evidence the judge saw:**

- `31 CFR 1010.310`: Sections 1010.310 through 1010.314 set forth the rules for the reporting by financial institutions of transactions in currency. Unless otherwise indicated, the transactions in currency reporting requirements in §§ 1010.310 through 1010.314 apply to all financial institutions. Each financial institution should refer to subpart C of its chapter X part for any additional transactions in currency reporting requirements.

- `31 CFR 1010.311`: Each financial institution other than a casino shall file a report of each deposit, withdrawal, exchange of currency or other payment or transfer, by, through, or to such financial institution which involves a transaction in currency of more than $10,000, except as otherwise provided in this section. In the case of the U.S. Postal Service, the obligation contained in the preceding sentence shall not apply to payments or transfers made solely in connection with the purchase of postage or philatelic products.

- `31 CFR 1010.330`: Assuming that in the ordinary course of business each betting window (or a central unit linking windows) does not have reason to know the identity of persons making wagers at other betting windows, each betting window would be deemed to be a separate currency recipient under paragraph (c)(13)(i) of this section. As no individual recipient received currency in excess of $10,000, no report need be made by P under this section. (d) Exceptions to the reporting requirements of 31 U.S.C. 5331—(1) Receipt is made with respect to a foreign currency transaction—(i) In general. [...] If, however, any part of the agreement to sell had been formulated in the United States, the foreign transaction except [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason: $12,000 exceeds $10,000 so CTR applies; answer says it is below the threshold.

---

### Case 934 (33/40) - intent: sox_internal_controls

**Query:** What is required of the controller regarding changes in internal control over financial reporting before a filing?

**Model's answer:**

> Before filing, the controller must evaluate any changes in internal control over financial reporting that occurred during the last fiscal quarter, especially if they're likely to materially affect the controls, as required by 17 CFR 240.13a-15(d). If such a change has happened, the controller must disclose it in the annual report per 17 CFR 229.308(c). Finally, the controller must ensure that the principal executive and principal financial officers certify the disclosures in the report, as stipulated in 17 CFR 240.15d-14(b).
> 
> Citations: 17 CFR 229.308, 17 CFR 240.13a-15, 17 CFR 240.15d-14

**Retrieved evidence the judge saw:**

- `17 CFR 229.308`: (b) Attestation report of the registered public accounting firm. If the registrant, other than a registrant that is an emerging growth company, as defined in Rule 405 of the Securities Act of 1933 (§ 230.405 of this chapter) or Rule 12b-2 of the Securities Exchange Act of 1934 (§ 240.12b-2 of this chapter), is an accelerated filer or a large accelerated filer (as defined in § 240.12b-2 of this chapter), provide the registered public accounting firm's attestation report on the registrant's internal control over financial reporting in the registrant's annual report containing the disclosure required by this Item. (c) Changes in internal control over financial reporting. [...] If the registrant [...]

- `17 CFR 240.13a-15`: The framework on which management's evaluation of the issuer's internal control over financial reporting is based must be a suitable, recognized control framework that is established by a body or group that has followed due-process procedures, including the broad distribution of the framework for public comment. Although there are many different ways to conduct an evaluation of the effectiveness of internal control over financial reporting to meet the requirements of this paragraph, an evaluation that is conducted in accordance with the interpretive guidance issued by the Commission in Release No. 34-55929 will satisfy the evaluation required by this paragraph. [...] Although there are many  [...]

- `17 CFR 240.15d-14`: Each principal executive and principal financial officer of the issuer, or persons performing similar functions, at the time of filing of the report must sign a certification. The principal executive and principal financial officers of an issuer may omit the portion of the introductory language in paragraph 4 as well as language in paragraph 4(b) of the certification that refers to the certifying officers' responsibility for designing, establishing and maintaining internal control over financial reporting for the issuer until the issuer becomes subject to the internal control over financial reporting requirements in § 240.13a-15 or § 240.15d-15. (b) Each periodic report containing financial  [...]

*Judge hint: answer should cite a regulation starting with "17 CFR".*

**YOUR VERDICT:** correct

AI reason: 13a-15(d), 229.308(c) and certification per 15d-14(b) are supported by evidence.

---

### Case 94 (34/40) - intent: info_sharing

**Query:** Is there a safe harbor for sharing SAR information with another bank?

**Model's answer:**

> When it comes to sharing SAR information with another bank, there's indeed a safe harbor under 31 CFR 1010.540, which provides protection from liability for voluntary information sharing among financial institutions, provided they comply with certain conditions. Specifically, the sharing must be for purposes consistent with the Bank Secrecy Act, and the institution must maintain adequate procedures to protect the security and confidentiality of the information shared. This safe harbor ensures that banks can collaborate without fear of liability for sharing necessary information to combat money laundering and terrorist financing.
> 
> Citations: 31 CFR 1020.320, 31 CFR 1010.540, 31 CFR 1010.520

**Retrieved evidence the judge saw:**

- `31 CFR 1010.520`: The information that a financial institution is required to report pursuant to paragraph (b)(3)(ii) of this section is information required to be reported in accordance with a Federal statute or rule promulgated thereunder, for purposes of subsection 3413(d) of the Right to Financial Privacy Act (12 U.S.C. 3413(d)) and subsection 502(e)(8) of the Gramm-Leach-Bliley Act (15 U.S.C. 6802(e)(8)). (5) No effect on law enforcement or regulatory investigations. Nothing in this subpart affects the authority of a Federal, State, or local law enforcement agency or officer, or FinCEN or another component of the Department of the Treasury, to obtain information directly from a financial institution. [.. [...]

- `31 CFR 1010.540`: (2) Association of financial institutions means a group or organization the membership of which is comprised entirely of financial institutions as defined in paragraph (a)(1) of this section. (b) Voluntary information sharing among financial institutions—(1) In general. Subject to paragraphs (b)(2), (b)(3), and (b)(4) of this section, a financial institution or an association of financial institutions may, under the protection of the safe harbor from liability described in paragraph (b)(5) of this section, transmit, receive, or otherwise share information with any other financial institution or association of financial institutions regarding individuals, entities, organizations, and countrie [...]

- `31 CFR 1020.320`: or (2) The underlying facts, transactions, and documents upon which a SAR is based, including but not limited to, disclosures: (i) To another financial institution, or any director, officer, employee, or agent of a financial institution, for the preparation of a joint SAR; or (ii) In connection with certain employment references or termination notices, to the full extent authorized in 31 U.S.C. 5318(g)(2)(B); or (B) The sharing by a bank, or any director, officer, employee, or agent of the bank, of a SAR, or any information that would reveal the existence of a SAR, within the bank's corporate organizational structure for purposes consistent with Title II of the Bank Secrecy Act as determined [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason (v2 second pass, full 1500-char evidence): unchanged. 1010.540 safe harbor is real, but the answer presents it as covering SAR information without noting SAR existence/contents cannot be shared except joint SAR (1020.320(e), shown in evidence). AMBIGUOUS (could read 'SAR information' as underlying facts).

---

### Case 505 (35/40) - intent: info_sharing

**Query:** Can we share the fact that a SAR was filed with another bank?

**Model's answer:**

> Sharing the fact that a SAR was filed with another bank is permissible under certain conditions. Specifically, 31 CFR 1020.320 allows for the sharing of a SAR within a bank's corporate structure or with another financial institution for the preparation of a joint SAR. However, disclosures to government authorities are restricted unless necessary for official duties, as per 31 CFR 1020.320(2). Always ensure compliance with these guidelines to maintain the confidentiality and legal protections outlined in these sections.
> 
> Citations: 31 CFR 1020.320, 31 CFR 1010.540, 31 CFR 1010.520

**Retrieved evidence the judge saw:**

- `31 CFR 1010.520`: law enforcement attaché in the case of a request by a foreign law enforcement agency, which has been named in the information request, the fact that FinCEN has requested or has obtained information under this section, except to the extent necessary to comply with such an information request. (2) Notwithstanding paragraph (b)(3)(iv)(B)(1) of this section, a financial institution authorized to share information under § 1010.540 may share information concerning an individual, entity, or organization named in a request from FinCEN in accordance with the requirements of such section. However, such sharing shall not disclose the fact that FinCEN has requested information concerning such individual [...]

- `31 CFR 1010.540`: (2) Association of financial institutions means a group or organization the membership of which is comprised entirely of financial institutions as defined in paragraph (a)(1) of this section. (b) Voluntary information sharing among financial institutions—(1) In general. Subject to paragraphs (b)(2), (b)(3), and (b)(4) of this section, a financial institution or an association of financial institutions may, under the protection of the safe harbor from liability described in paragraph (b)(5) of this section, transmit, receive, or otherwise share information with any other financial institution or association of financial institutions regarding individuals, entities, organizations, and countrie [...]

- `31 CFR 1020.320`: A suspicious transaction shall be reported by completing a Suspicious Activity Report (“SAR”), and collecting and maintaining supporting documentation as required by paragraph (d) of this section. (2) Where to file. The SAR shall be filed with FinCEN in a central location, to be determined by FinCEN, as indicated in the instructions to the SAR. (3) When to file. A bank is required to file a SAR no later than 30 calendar days after the date of initial detection by the bank of facts that may constitute a basis for filing a SAR. [...] A bank is not required to file a SAR for a robbery or burglary committed or attempted that is reported to appropriate law enforcement authorities, or for lost, mi [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason (v2 second pass, full 1500-char evidence): unchanged. Joint-SAR and corporate-structure exceptions match 1020.320(e) shown in evidence; the government-authority sentence is odd but not wrong. AMBIGUOUS (answer is hedged 'permissible' rather than a clear 'generally no').

---

### Case 190 (36/40) - intent: fda_e_records

**Query:** Does our system need identity verification for clinical trial records to comply with FDA electronic records rules?

**Model's answer:**

> For compliance with FDA electronic records rules under 21 CFR Part 11, your system doesn't need identity verification for clinical trial records because Part 11 doesn't address identity verification. However, if the clinical trial records involve protected health information, then 45 CFR 164.514(h)(1) requires verifying the identity of anyone requesting access to such protected health information unless their identity or authority is already known.
> 
> Citations: 21 CFR 11.1, 45 CFR 164.514, 31 CFR 1010.410

**Retrieved evidence the judge saw:**

- `21 CFR 11.1`: (d) Electronic records that meet the requirements of this part may be used in lieu of paper records, in accordance with § 11.2, unless paper records are specifically required. (e) Computer systems (including hardware and software), controls, and attendant documentation maintained under this part shall be readily available for, and subject to, FDA inspection. (f) This part does not apply to records required to be established or maintained by §§ 1.326 through 1.368 of this chapter. Records that satisfy the requirements of part 1, subpart J of this chapter, but that also are required under other applicable statutory provisions or regulations, remain subject to this part. [...] (c) Where electro [...]

- `31 CFR 1010.410`: This information need not be retained in any particular manner, so long as the financial institution is able to retrieve the information required by this paragraph, either by accessing transmittal of funds records directly or through reference to some other record maintained by the financial institution. (5) Verification. Where verification is required under paragraphs (e)(2) and (e)(3) of this section, a financial institution shall verify a person's identity by examination of a document (other than a customer signature card), preferably one that contains the person's name, address, and photograph, that is normally acceptable by financial institutions as a means of identification when cashin [...]

- `45 CFR 164.514`: The code or other means of record identification is not derived from or related to information about the individual and is not otherwise capable of being translated so as to identify the individual; and (2) Security. The covered entity does not use or disclose the code or other means of record identification for any other purpose, and does not disclose the mechanism for re-identification. (d)(1) Standard: minimum necessary requirements. In order to comply with § 164.502(b) and this section, a covered entity must meet the requirements of paragraphs (d)(2) through (d)(5) of this section with respect to a request for, or the use and disclosure of, protected health information. (2) Implementatio [...]

*Judge hint: answer should cite a regulation starting with "21 CFR 11".*

**YOUR VERDICT:** incorrect

AI reason: Claims Part 11 does not address identity verification; wrong (11.100(b)); relies on HIPAA instead.

---

### Case 351 (37/40) - intent: sox_internal_controls

**Query:** What is required of the CFO regarding internal control over financial reporting before a filing?

**Model's answer:**

> Before a filing, the CFO must ensure that internal controls over financial reporting are in place and functioning effectively, as outlined in 17 CFR 240.13a-15(f). This involves designing and overseeing a process that provides reasonable assurance regarding the reliability of financial reporting and the preparation of financial statements. Additionally, the CFO must certify the effectiveness of these controls in the annual and quarterly reports, as required by 17 CFR 240.13a-14, ensuring that any material changes to the internal control structure are disclosed.
> 
> Citations: 17 CFR 240.13a-15, 17 CFR 229.308, 17 CFR 240.13a-14

**Retrieved evidence the judge saw:**

- `17 CFR 229.308`: (2) A statement identifying the framework used by management to evaluate the effectiveness of the registrant's internal control over financial reporting as required by paragraph (c) of § 240.13a-15 or § 240.15d-15 of this chapter; (3) Management's assessment of the effectiveness of the registrant's internal control over financial reporting as of the end of the registrant's most recent fiscal year, including a statement as to whether or not internal control over financial reporting is effective. This discussion must include disclosure of any material weakness in the registrant's internal control over financial reporting identified by management. [...] Management is not permitted to conclude t [...]

- `17 CFR 240.13a-14`: Each principal executive and principal financial officer of the issuer, or persons performing similar functions, at the time of filing of the report must sign a certification. The principal executive and principal financial officers of an issuer may omit the portion of the introductory language in paragraph 4 as well as language in paragraph 4(b) of the certification that refers to the certifying officers' responsibility for designing, establishing and maintaining internal control over financial reporting for the issuer until the issuer becomes subject to the internal control over financial reporting requirements in § 240.13a-15 or § 240.15d-15. (b) Each periodic report containing financial  [...]

- `17 CFR 240.13a-15`: The framework on which management's evaluation of the issuer's internal control over financial reporting is based must be a suitable, recognized control framework that is established by a body or group that has followed due-process procedures, including the broad distribution of the framework for public comment. Although there are many different ways to conduct an evaluation of the effectiveness of internal control over financial reporting to meet the requirements of this paragraph, an evaluation that is conducted in accordance with the interpretive guidance issued by the Commission in Release No. 34-55929 will satisfy the evaluation required by this paragraph. [...] Although there are many  [...]

*Judge hint: answer should cite a regulation starting with "17 CFR".*

**YOUR VERDICT:** correct

AI reason: Cites 13a-15(f), certification under 13a-14 and 229.308 disclosures; reasonably supported.

---

### Case 200 (38/40) - intent: aml_program

**Query:** What are the minimum requirements for an AML program's employee training program at a de novo bank?

**Model's answer:**

> For a de novo bank's AML program, the minimum requirement for employee training is found in 31 CFR 1020.210(2)(iv), which mandates that the bank must include training for appropriate personnel as part of its written anti-money laundering program. This training ensures that employees understand the bank's internal controls and compliance procedures to effectively identify and report suspicious transactions.
> 
> Citations: 31 CFR 1020.210, 31 CFR 1020.220, 31 CFR 1010.605, 31 CFR 1020.200

**Retrieved evidence the judge saw:**

- `31 CFR 1010.605`: (m) Private banking account means an account (or any combination of accounts) maintained at a covered financial institution that: (1) Requires a minimum aggregate deposit of funds or other assets of not less than $1,000,000; (2) Is established on behalf of or for the benefit of one or more non-U.S. persons who are direct or beneficial owners of the account; and (3) Is assigned to, or is administered or managed by, in whole or in part, an officer, employee, or agent of a covered financial institution acting as a liaison between the covered financial institution and the direct or beneficial owner of the account. (n) Regulated affiliate. (1) The term regulated affiliate means a foreign shell ba [...]

- `31 CFR 1020.200`: Banks are subject to the program requirements set forth and cross referenced in this subpart. Banks should also refer to subpart B of part 1010 of this chapter for program requirements contained in that subpart which apply to banks.

- `31 CFR 1020.210`: (a) Anti-money laundering program requirements for banks regulated by a Federal functional regulator, including banks, savings associations, and credit unions. A bank regulated by a Federal functional regulator shall be deemed to satisfy the requirements of 31 U.S.C. 5318(h)(1) if it implements and maintains an anti-money laundering program that: (1) Complies with the requirements of §§ 1010.610 and 1010.620 of this chapter; (2) Includes, at a minimum: (i) A system of internal controls to assure ongoing compliance; (ii) Independent testing for compliance to be conducted by bank personnel or by an outside party; (iii) Designation of an individual or individuals responsible for coordinating an [...]

- `31 CFR 1020.220`: (a) Customer Identification Program: minimum requirements—(1) In general. A bank required to have an anti-money laundering compliance program under the regulations implementing 31 U.S.C. 5318(h), 12 U.S.C. 1818(s), or 12 U.S.C. 1786(q)(1) must implement a written Customer Identification Program (CIP) appropriate for the bank's size and type of business that, at a minimum, includes each of the requirements of paragraphs (a)(1) through (5) of this section. The CIP must be a part of the anti-money laundering compliance program. (2) Identity verification procedures. The CIP must include risk-based procedures for verifying the identity of each customer to the extent reasonable and practicable. [. [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** correct

AI reason: Training prong of 1020.210(a)(2)(iv) supported (in trimmed text).

---

### Case 313 (39/40) - intent: info_sharing

**Query:** Is there a safe harbor for sharing SAR information with a law enforcement agency?

**Model's answer:**

> When it comes to sharing SAR information with law enforcement agencies, there's no outright safe harbor, but there are protections in place. Specifically, 31 CFR 1010.540 provides that financial institutions sharing information voluntarily among themselves are protected from liability, provided they follow certain guidelines. However, 31 CFR 1020.320 restricts disclosures of SARs by government authorities to only what's necessary for fulfilling official duties under the Bank Secrecy Act, which generally excludes sharing for non-official purposes.
> 
> Citations: 31 CFR 1010.520, 31 CFR 1010.540, 31 CFR 1020.320

**Retrieved evidence the judge saw:**

- `31 CFR 1010.520`: (a) Definitions. For purposes of this section: (1) Financial institution means any financial institution described in 31 U.S.C. 5312(a)(2). (2) Law enforcement agency means a Federal, State, local, or foreign law enforcement agency with criminal investigative authority, provided that in the case of a foreign law enforcement agency, such agency is from a jurisdiction that is a party to a treaty that provides, or in the determination of FinCEN is from a jurisdiction that otherwise allows, law enforcement agencies in the United States reciprocal access to information comparable to that obtained under this section. (b) Information requests based on credible evidence concerning terrorist activity [...]

- `31 CFR 1010.540`: 6801), and applicable regulations issued thereunder, with regard to the protection of its customers' nonpublic personal information. (5) Safe harbor from certain liability—(i) In general. A financial institution or association of financial institutions that shares information pursuant to paragraph (b) of this section shall be protected from liability for such sharing, or for any failure to provide notice of such sharing, to an individual, entity, or organization that is identified in such sharing, to the full extent provided in subsection 314(b) of Public Law 107-56. (ii) Limitation. [...] (2) Association of financial institutions means a group or organization the membership of which is comp [...]

- `31 CFR 1020.320`: (A) The disclosure by a bank, or any director, officer, employee, or agent of a bank, of: (1) A SAR, or any information that would reveal the existence of a SAR, to FinCEN or any Federal, State, or local law enforcement agency, or any Federal regulatory authority that examines the bank for compliance with the Bank Secrecy Act, or any State regulatory authority administering a State law that requires the bank to comply with the Bank Secrecy Act or otherwise authorizes the State authority to ensure that the bank complies with the Bank Secrecy Act; or (2) The underlying facts, transactions, and documents upon which a SAR is based, including but not limited to, disclosures: [...] (1) A SAR, or a [...]

*Judge hint: answer should cite a regulation starting with "31 CFR".*

**YOUR VERDICT:** incorrect

AI reason (v2 second pass, full 1500-char evidence): unchanged. Says there is no safe harbor and cites the inter-bank 1010.540 harbor; evidence (1020.320(e)(1)(i)(A)) shows disclosure to law enforcement is authorized, which the answer never says.

---

### Case 1069 (40/40) - intent: sox_internal_controls

**Query:** What does SOX require the CFO to certify about disclosure controls and procedures?

**Model's answer:**

> Under SOX, the CFO is required to certify that the issuer's disclosure controls and procedures are effective in ensuring that information required to be disclosed in the reports filed under the Act is accumulated and communicated to management, including the principal executive and principal financial officers, to allow timely decisions regarding required disclosure (17 CFR 240.13a-15). This certification must be included in the periodic reports containing financial statements filed by the issuer (17 CFR 240.13a-14 and 17 CFR 240.15d-14). The CFO must also attest to the reliability of these controls and procedures.
> 
> Citations: 17 CFR 240.13a-15, 17 CFR 240.13a-14, 17 CFR 240.15d-14

**Retrieved evidence the judge saw:**

- `17 CFR 240.13a-14`: (a) Each report, including transition reports, filed on Form 10-Q, Form 10-K, Form 20-F or Form 40-F (§ 249.308a, § 249.310, § 249.220f or § 249.240f of this chapter) under Section 13(a) of the Act (15 U.S.C. 78m(a)), other than a report filed by an Asset-Backed Issuer (as defined in § 229.1101 of this chapter) or a report on Form 20-F filed under § 240.13a-19, must include certifications in the form specified in the applicable exhibit filing requirements of such report and such certifications must be filed as an exhibit to such report. Each principal executive and principal financial officer of the issuer, or persons performing similar functions, at the time of filing of the report must sig [...]

- `17 CFR 240.13a-15`: (a) Every issuer that has a class of securities registered pursuant to section 12 of the Act (15 U.S.C. 781), other than an Asset-Backed Issuer (as defined in § 229.1101 of this chapter), a small business investment company registered on Form N-5 (§§ 239.24 and 274.5 of this chapter), or a unit investment trust as defined in section 4(2) of the Investment Company Act of 1940 (15 U.S.C. 80a-4(2)), must maintain disclosure controls and procedures (as defined in paragraph (e) of this section) and, if the issuer either had been required to file an annual report pursuant to section 13(a) or 15(d) of the Act (15 U.S.C. [...] 80a-4(2)), must maintain disclosure controls and procedures (as defined i [...]

- `17 CFR 240.15d-14`: (a) Each report, including transition reports, filed on Form 10-Q, Form 10-K, Form 20-F or Form 40-F (§ 249.308a, § 249.310, § 249.220f or § 249.240f of this chapter) under section 15(d) of the Act (15 U.S.C. 78o(d)), other than a report filed by an Asset-Backed Issuer (as defined in § 229.1101 of this chapter) or a report on Form 20-F filed under § 240.15d-19, must include certifications in the form specified in the applicable exhibit filing requirements of such report, and such certifications must be filed as an exhibit to such report. Each principal executive and principal financial officer of the issuer, or persons performing similar functions, at the time of filing of the report must si [...]

*Judge hint: answer should cite a regulation starting with "17 CFR".*

**YOUR VERDICT:** incorrect

AI reason (v2 second pass, full 1500-char evidence): unchanged. 13a-14/15d-14 evidence supports the CFO certifying in periodic reports; content of the certification is not shown but is accurate; 'attest to reliability' is padding. AMBIGUOUS.

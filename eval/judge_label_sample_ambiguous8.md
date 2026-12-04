# Judge hand-labelling sample (issue #19)

For each case write `correct` or `incorrect` after `YOUR VERDICT:` (leave blank to skip).

**Definition.** CORRECT = the answer is substantively correct and genuinely responsive to the question, not just name-dropping the right section; it is checked against the retrieved regulatory text shown, and an answer that contradicts that text, or states a threshold/deadline/requirement the text does not support, is INCORRECT. (Taken from the judge prompt in eval/llm_judge.py.)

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

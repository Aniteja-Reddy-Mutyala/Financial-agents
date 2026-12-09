# Research agent: how to use it

What it does: researches a topic on the open web (using a free DuckDuckGo search) and writes a synthesized report that lists its sources. Use it for current news, companies, technologies or anything the regulatory text does not cover. It looks into at most three topics per request.

How to phrase requests: name the topic or question and, if you like, ask for "with sources". You can also attach a PDF or text file (.pdf, .txt) in the Research page or with the research command line tool, and add a focus such as "focus on cloud skills". Questions about what a regulation requires belong to the Compliance agent instead.

Example requests:
- "Research recent FinCEN guidance on crypto mixers, with sources"
- "Look up recent news about HIPAA enforcement actions"
- "Find current best practices for Kubernetes security"
- "What are banks saying about AI in AML monitoring?"

Limits: results depend on what the search returns. The search sometimes returns nothing, in which case you get a short notice instead of a report. Findings come from public web pages and are summarized by a language model, so verify the sources before relying on them. It does not search your own calendar, email, cases or reviews.

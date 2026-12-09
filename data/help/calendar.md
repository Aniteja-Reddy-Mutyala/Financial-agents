# Calendar agent: how to use it

What it does: manages your own local calendar. It can book a meeting, check whether a time is free, and list your meetings. If the time you ask for is already taken, it does not double book and proposes up to three free alternative slots within business hours (9am to 5pm).

How to phrase requests: give a title or attendee, a date and time, and optionally a duration in minutes. Relative dates such as "next Tuesday" or "tomorrow" are understood.

Example requests:
- "Book a 30 minute meeting with Jane next Tuesday at 2pm"
- "Am I free tomorrow at 10am?"
- "What's on my calendar this week?"
- "Show my meetings for Friday"
- "Schedule a one hour SAR review on the 15th at 3pm"

Limits: this is a local simulation. Events are saved in a small file on this machine; it is not connected to Google Calendar or Outlook, no invitations go out, and attendees are never contacted. It cannot move or cancel events. If the details are too vague to book (no time, for example), it asks you to restate the request.

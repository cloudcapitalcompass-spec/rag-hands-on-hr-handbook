"""
handbook_data.py - the master copy of Northstar Labs' HR handbook

The lab reads its notes from the text files in the `knowledge/` folder. Those
files are yours to change, add to, or even break while you learn.

This file keeps a safe copy of the six original notes, so the lab can always
fix itself:

    - If `knowledge/` is missing or empty, any step puts the notes back.
    - `python3 00_setup_and_verify.py` puts back any original note you deleted.
    - `python3 00_setup_and_verify.py --reset` puts every original note back
      exactly as it was.

Northstar Labs and every rule below are made up. No AI has ever read them.
So the only way to answer correctly is to look them up, which is the exact
job RAG does.

How every note is laid out (the slicing code depends on it):
    line 1       a title
    blank line
    paragraph    one topic
    blank line
    paragraph    the next topic ...
"""

DEFAULT_NOTES = {
    "leave_policy.txt": """\
Northstar Labs - Leave Policy

Annual leave: every full-time employee gets 22 days of paid annual leave each calendar year. New joiners earn leave from their first day, calculated pro rata for the rest of the year.

Carry forward: you can carry up to 8 unused annual leave days into the next year. Anything above 8 days expires on 31 December, and unused days are not paid out in cash.

Sick leave: you get 10 paid sick days a year. You do not need a doctor's note for 1 or 2 days off. For 3 or more days in a row, upload a medical certificate on the HR portal when you return.

Approval notice: ask your manager at least 5 working days ahead for a holiday of 3 days or longer. Single-day requests only need 24 hours' notice, except on Fridays before a long weekend, which need 3 days' notice.

Parental and bereavement leave: new parents get 16 weeks of paid parental leave, which can be taken in one block or split into two blocks within the first year. Bereavement leave is 5 paid days for immediate family.
""",

    "wfh_and_hours.txt": """\
Northstar Labs - Hybrid Work and Office Hours

Core hours: everyone is expected to be reachable between 10:30 and 16:00, Monday to Friday. You can start as early as 8:00 or finish as late as 20:00 as long as you cover those core hours.

Hybrid schedule: you may do your job from home up to 2 days a week, with your manager's agreement. Tuesdays and Wednesdays are anchor days when most teams meet in the Bengaluru office.

Friday finish: on the last Friday of every month, the office closes early at 15:00 for a team chai break. No meetings should be booked after 14:30 on that day.

Home-desk stipend: new hires get a one-time 15,000 rupee stipend to buy a chair, desk or monitor for home. Keep the GST invoice and claim it within your first 90 days.

Public holidays: the company observes 12 fixed public holidays each year, plus 2 optional festival days that you can pick from the HR calendar.
""",

    "health_insurance.txt": """\
Northstar Labs - Medical Cover and Insurance

Who is covered: every employee is enrolled from day one on our group medical plan, up to 8 lakh rupees a year. Your spouse and up to two children are included at no extra cost.

Adding dependants: you can add your mother and father (or in-laws) within 30 days of joining by paying a top-up premium of 9,000 rupees a year. After 30 days, dependants can only be added at the April renewal.

Cashless care: show your digital e-card from the MediCare app at any network clinic for cashless treatment. For non-network clinics, pay upfront and upload the discharge summary and receipts within 15 days.

Dental and vision: routine dental cleanings and prescription glasses are covered up to 12,000 rupees a year per family. Cosmetic dental work is not included.

Mental health: every employee gets 6 free, confidential counselling sessions a year through MindEase. HR is never told who uses the service.
""",

    "expense_claims.txt": """\
Northstar Labs - Travel and Expense Claims

Meal limits: when travelling for work, you can claim up to 1,200 rupees a day for meals. Alcohol is never reimbursable, even with a client dinner.

Travel and stays: book flights and hotels through the TravelDesk portal at least 7 days ahead. Economy class is standard for all flights under 6 hours.

Receipts and deadlines: submit all claims with clear photos of the receipts within 30 days of the trip. Claims without a receipt are only accepted for local auto or metro fares under 300 rupees.

Payout cycle: approved claims submitted by the 20th of the month are paid with that month's salary. Claims approved after the 20th are paid the next month.

Non-reimbursable items: personal phone bills, gym memberships, parking fines and airport lounge upgrades are not covered.
""",

    "office_shuttle.txt": """\
Northstar Labs - Office Shuttle and Late-Night Cabs

Routes: free AC shuttles run from Indiranagar, Koramangala, Whitefield and Hebbal straight to the Bellandur office. Book your seat on the CommuteApp the evening before.

Morning timings: shuttles leave the pickup points at 7:45 and 8:45, Monday to Friday. The bus waits at most 3 minutes at each stop, so be there a little early.

Evening timings: return shuttles leave the Bellandur office at 17:30, 18:30 and 19:30. There is no shuttle service on weekends or public holidays.

Late-night cabs: if you work past 20:30, the company pays for a verified cab home through SafeRide. Women employees can book a free cab any time after 19:00, with a security escort on request.

Parking: basement car parking is free for employees with a registered sticker. Visitor spots must be booked at the ground-floor reception a day ahead.
""",

    "laptop_and_it.txt": """\
Northstar Labs - Laptop and IT Rules

Hardware: every new hire chooses a MacBook or ThinkPad on day one. Laptops are replaced every 3 years, or sooner if a hardware fault cannot be repaired.

Software rules: only install apps from the company Software Centre. If you need a new tool for your job, raise a ticket on the IT portal; most requests are approved within 2 working days.

Lost or stolen devices: report a missing laptop or work phone to the IT security desk within 2 hours so we can lock and wipe it remotely. Call the 24/7 hotline on extension 9900 or email security@northstarlabs.example.

Helpdesk hours: the walk-in IT desk on Floor 3 is open 9:00 to 18:00, Monday to Friday. Outside those hours, only urgent security or outage tickets are answered.

Leaving the company: return your laptop, charger and access badge on your last working day. Personal files should be removed before handover.
""",
}

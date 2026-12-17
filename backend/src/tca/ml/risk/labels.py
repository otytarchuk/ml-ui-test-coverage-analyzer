"""Hand-assigned business priority of every generated requirement.

The question asked for each one: "if this broke in production, how bad is it?" Money,
sign-in, data and the main flow of the product are Critical; supporting flows High;
convenience Medium; cosmetic or reporting extras Low. A test case's priority is then
derived from its requirement in `synth.py`, with the per-team noise a real suite has.
"""

from tca.domain import Priority

C, H, M, L = Priority.CRITICAL, Priority.HIGH, Priority.MEDIUM, Priority.LOW

REQUIREMENT_PRIORITY: dict[str, dict[str, Priority]] = {
    "banking": {
        "Customer sees balances of all accounts": C,
        "Download account statements as PDF": M,
        "Transfer money between own accounts": C,
        "Send a payment to a new payee by IBAN": C,
        "Schedule recurring standing orders": H,
        "Freeze and unfreeze a debit card": H,
        "Set a monthly spending limit on a card": M,
        "Two-factor sign-in with an authenticator app": C,
        "Session times out after inactivity": H,
    },
    "travel": {
        "Search flights by route and date": C,
        "Filter results by stops and departure time": L,
        "Choose seats on the seat map": M,
        "Add checked baggage to a booking": M,
        "Enter passenger details": H,
        "Cancel a booking and get a refund": H,
        "Online check-in and boarding pass": H,
        "Book a hotel room for given nights": H,
    },
    "hr": {
        "Employees request annual leave": H,
        "Managers approve or reject leave requests": H,
        "Show remaining leave balance": M,
        "Download monthly payslips": M,
        "Update bank details for salary": C,
        "Search the employee directory": L,
        "Onboarding checklist for new hires": L,
        "Submit a self-assessment for the performance review": M,
    },
    "learning": {
        "Browse the course catalogue": L,
        "Enrol in a course": C,
        "Watch video lessons and resume progress": M,
        "Take a graded quiz with a pass mark": H,
        "Limit quiz attempts": M,
        "Issue a certificate after course completion": H,
        "Instructors grade assignments": H,
        "Export learner progress report": L,
    },
    "tracker": {
        "Create an issue with type and priority": C,
        "Move issues across the board": H,
        "Comment on issues and mention teammates": M,
        "Filter issues with saved queries": L,
        "Plan a sprint from the backlog": H,
        "Burndown chart for the active sprint": L,
        "Manage project members and roles": H,
        "Email digest of issue updates": L,
    },
    "clinic": {
        "Book an appointment with a doctor": C,
        "Reschedule or cancel an appointment": H,
        "Appointment reminders by SMS": M,
        "View lab results": C,
        "Download visit summaries": M,
        "Request a repeat prescription": H,
        "Pay outstanding invoices online": C,
        "Manage family members": M,
    },
    "chat": {
        "Send direct messages": C,
        "Edit and delete own messages": M,
        "Create public and private channels": H,
        "Pin important messages in a channel": L,
        "Share files in conversations": M,
        "Search message history": M,
        "Show online status and do not disturb": L,
        "Deactivate a user account": H,
    },
    "fitness": {
        "Log a workout with exercises and sets": C,
        "Track runs with GPS": H,
        "Set weekly activity goals": M,
        "Count calories from meals": M,
        "Follow friends and see their activity": L,
        "Sync data from a smartwatch": H,
        "Upgrade to the premium plan": C,
    },
}

STRAY_PRIORITY: dict[str, Priority] = {
    "Application loads without console errors": H,
    "Footer shows the current version": L,
    "Help link opens the documentation": L,
    "Cookie banner can be dismissed": M,
    "Page title matches the product name": L,
    "Dark mode toggle switches the theme": L,
    "Language switcher changes the UI language": M,
    "404 page for an unknown address": L,
}

"""Hand-written requirement / test case material for generated training projects.

Format, per domain:

    Component | Requirement title | Requirement description
      - Test case title :: step; step; step => expected result

None of the domains is a web shop, so nothing here overlaps the demo app that the
linker is evaluated on.
"""

DOMAINS: dict[str, str] = {
    "banking": """
Accounts | Customer sees balances of all accounts | The overview lists every account with current and available balance.
  - Overview lists checking and savings accounts :: Open the Accounts overview; Look at the account list => Both accounts are listed with balances
  - Available balance excludes pending card payments :: Open the checking account; Compare current and available amounts => Available amount is lower by the pending payment
  - Closed accounts are hidden from the overview :: Open the Accounts overview => The closed savings account is not shown
Accounts | Download account statements as PDF | Monthly statements can be downloaded for the last 24 months.
  - Download last month's statement :: Open Statements; Pick the previous month; Click Download PDF => A PDF file is downloaded
  - Statements older than two years are not offered :: Open Statements; Open the year picker => The oldest year is two years back
Transfers | Transfer money between own accounts | Customer moves money between their own accounts instantly.
  - Move 50 EUR from checking to savings :: Open Transfers; Choose checking as source and savings as destination; Enter 50 as the amount; Confirm the transfer => Both balances change by 50
  - Transfer above the available balance is blocked :: Open Transfers; Enter an amount larger than the balance; Confirm => Error 'Insufficient funds' is shown
Transfers | Send a payment to a new payee by IBAN | Payments to new payees need a valid IBAN and a one-time code.
  - Pay a new payee with a valid IBAN :: Open Payments; Add payee Anna Novak with IBAN IE29AIBK93115212345678; Enter the SMS code; Send 20 EUR => Payment appears as pending
  - Invalid IBAN is rejected :: Open Payments; Type IBAN IE00XXXX into the IBAN field => Message 'IBAN is not valid' appears
  - Wrong one-time code blocks the payment :: Start a payment to a new payee; Enter code 000000 => The payment is not sent
Transfers | Schedule recurring standing orders | A standing order repeats a payment weekly or monthly until cancelled.
  - Create a monthly standing order for rent :: Open Standing orders; Click New; Choose Monthly and the 1st day; Save => The order is listed with the next run date
  - Cancel a standing order :: Open Standing orders; Click Cancel next to the rent order; Confirm => The order disappears from the list
Cards | Freeze and unfreeze a debit card | A frozen card declines all new payments until unfrozen.
  - Freeze the debit card :: Open Cards; Toggle Freeze card on => Card status shows Frozen
  - Unfreeze restores card payments :: Open Cards; Toggle Freeze card off => Card status shows Active
Cards | Set a monthly spending limit on a card | Payments over the chosen limit are declined.
  - Lower the card limit to 500 :: Open Cards; Open Limits; Set the monthly limit to 500; Save => New limit 500 is shown
  - Limit above the bank maximum is not accepted :: Open Limits; Enter 100000 => Validation message about the maximum appears
Security | Two-factor sign-in with an authenticator app | After the password, a six-digit code from the app is required.
  - Sign in with password and authenticator code :: Enter the customer number and password; Enter the code from the app => Dashboard opens
  - Expired authenticator code is refused :: Enter an old code => Error 'Code expired' is displayed
Security | Session times out after inactivity | After 5 minutes without activity the customer is signed out.
  - Idle session ends after five minutes :: Sign in; Wait five minutes without clicking => The sign-in page is shown with a timeout notice
""",
    "travel": """
Search | Search flights by route and date | Travellers search one-way or return flights between two airports.
  - Search one-way flights Dublin to Lisbon :: Enter Dublin in From; Enter Lisbon in To; Pick a date next month; Click Search => A list of flights is shown
  - Return date before departure is not allowed :: Choose Return; Pick a return date earlier than departure => The Search button stays disabled
Search | Filter results by stops and departure time | Results can be limited to direct flights and to a time window.
  - Show only direct flights :: Run a search; Tick Direct only => Every result has zero stops
  - Morning departures filter :: Run a search; Choose the Morning time window => All flights leave before noon
Booking | Choose seats on the seat map | Travellers pick a seat per passenger; occupied seats cannot be chosen.
  - Pick a window seat :: Open the seat map for the outbound flight; Click seat 12A => 12A is marked as selected
  - Occupied seat cannot be chosen :: Click a grey seat => Nothing is selected and a tooltip says Occupied
Booking | Add checked baggage to a booking | Bags can be added per passenger during booking and later.
  - Add one 20 kg bag :: Open Extras; Set the bag count to 1 => The fare total increases by the bag price
  - Add a bag to an existing booking :: Open My trips; Choose the booking; Click Add bag => The bag is listed on the booking
Booking | Enter passenger details | Names must match the passport; date of birth is required for infants.
  - Passenger name with accents is accepted :: Enter first name Zoë and last name Müller; Continue => The next step opens
  - Infant without date of birth is blocked :: Add an infant passenger; Leave date of birth empty; Continue => Error 'Date of birth is required'
Trips | Cancel a booking and get a refund | Flexible fares can be cancelled for a refund to the original card.
  - Cancel a flexible fare :: Open My trips; Click Cancel booking; Confirm => Status changes to Cancelled and a refund amount is shown
  - Basic fare shows no refund :: Open a basic fare booking; Click Cancel booking => Refund amount is zero
Trips | Online check-in and boarding pass | Check-in opens 24 hours before departure; a boarding pass can be downloaded.
  - Check in one day before the flight :: Open My trips; Click Check in; Confirm passengers => Boarding pass is available
  - Check-in is closed too early :: Open a booking three days ahead => The Check in button is not shown
Hotels | Book a hotel room for given nights | Users choose dates, guests and a room type and pay a deposit.
  - Book a double room for two nights :: Search hotels in Lisbon; Pick two nights; Choose Double room; Pay the deposit => Booking reference is displayed
  - No rooms left shows sold out :: Choose a fully booked date => The room card says Sold out
""",
    "hr": """
Leave | Employees request annual leave | Employees submit leave requests with dates and an optional comment.
  - Request three days of annual leave :: Open Time off; Click New request; Pick 3 working days; Submit => Request shows status Pending
  - Overlapping request is refused :: Request leave on dates already requested => Error 'Dates overlap an existing request'
Leave | Managers approve or reject leave requests | Managers see team requests and approve or reject with a reason.
  - Manager approves a pending request :: Sign in as a manager; Open Team requests; Click Approve => Status changes to Approved
  - Rejection needs a reason :: Click Reject; Leave the reason empty; Confirm => Validation message asks for a reason
Leave | Show remaining leave balance | The balance counts approved and pending days for the current year.
  - Balance drops after approval :: Note the leave balance; Get a 2-day request approved => Balance is 2 days lower
  - Carry-over days are shown separately :: Open Time off => Carried over days appear on their own line
Payroll | Download monthly payslips | Employees download payslips as PDF for any month of employment.
  - Download the March payslip :: Open Payslips; Choose March; Click Download => A PDF is downloaded
  - No payslips before the start date :: Open Payslips; Open the month list => Months before the hire date are missing
Payroll | Update bank details for salary | Changes to bank details need a second confirmation by email.
  - Change the salary account :: Open Payroll settings; Enter a new IBAN; Save; Confirm via the email link => New IBAN is shown as active
  - Unconfirmed change is not applied :: Save a new IBAN without confirming => Old IBAN stays active
People | Search the employee directory | Search by name, team or skill; results show photo and role.
  - Find a colleague by surname :: Type Kowalski into the directory search => Jan Kowalski appears first
  - Search by skill :: Search for Python => Employees with the Python skill are listed
People | Onboarding checklist for new hires | New hires see tasks for their first week; HR sees progress.
  - New hire completes a checklist task :: Sign in as a new hire; Tick 'Upload ID document' => Progress bar increases
  - HR sees onboarding progress :: Sign in as HR; Open Onboarding => Each new hire shows percent done
Reviews | Submit a self-assessment for the performance review | Employees fill the form before the review deadline.
  - Submit self-assessment :: Open Reviews; Fill in all questions; Click Submit => Form becomes read-only
  - Late submission is blocked :: Open a review after the deadline => Submit is disabled with a deadline note
""",
    "learning": """
Courses | Browse the course catalogue | Learners browse courses by topic and level.
  - Filter courses by beginner level :: Open Catalogue; Choose Beginner => Only beginner courses are listed
  - Topic page lists its courses :: Click the Data Science topic => Courses tagged Data Science are shown
Courses | Enrol in a course | Free courses enrol instantly; paid courses need a licence seat.
  - Enrol in a free course :: Open the Intro to SQL course; Click Enrol => Course appears in My learning
  - No seats left blocks enrolment :: Open a paid course with no seats; Click Enrol => Message 'No licences available'
Lessons | Watch video lessons and resume progress | Progress is saved so learners continue where they stopped.
  - Resume a lesson where it was paused :: Play lesson 2 to 3:10; Leave the page; Open lesson 2 again => Playback starts at 3:10
  - Finished lesson gets a tick :: Watch lesson 1 to the end => Lesson 1 shows a check mark in the outline
Quizzes | Take a graded quiz with a pass mark | Quizzes are scored automatically; 70% is needed to pass.
  - Pass a quiz with 8 of 10 :: Answer the quiz with 8 correct answers; Submit => Result says Passed 80%
  - Fail a quiz and retry :: Submit with 5 correct answers; Click Retry => A new attempt starts
Quizzes | Limit quiz attempts | Each quiz allows at most three attempts.
  - Fourth attempt is not allowed :: Use three attempts; Open the quiz again => Start button is disabled with 'No attempts left'
Certificates | Issue a certificate after course completion | A PDF certificate with the learner's name is issued once all modules are done.
  - Certificate after finishing all modules :: Complete every module; Open Certificates => Certificate for the course can be downloaded
  - No certificate for unfinished course :: Open Certificates with one module left => The course is not listed
Admin | Instructors grade assignments | Instructors open submissions, give a score and feedback.
  - Grade a submitted assignment :: Sign in as instructor; Open Submissions; Enter score 18/20 and feedback; Save => Learner sees the grade
  - Score above maximum is rejected :: Enter 25/20 => Error 'Score exceeds maximum'
Admin | Export learner progress report | Admins export progress per course as CSV.
  - Export progress for one course :: Open Reports; Choose the SQL course; Click Export CSV => A CSV with one row per learner is downloaded
""",
    "tracker": """
Issues | Create an issue with type and priority | Users create bugs, tasks and stories with a title, priority and assignee.
  - Create a bug with high priority :: Click Create; Choose type Bug; Enter a title; Set priority High; Save => Issue key is shown
  - Title is required :: Click Create; Leave the title empty; Save => Field 'Title' is highlighted as required
Issues | Move issues across the board | Issues move between To do, In progress and Done by drag and drop.
  - Drag an issue to In progress :: Open the board; Drag PRJ-12 to In progress => The card stays in the new column after reload
  - Done issues get a resolution date :: Move an issue to Done => Resolved date is filled in
Issues | Comment on issues and mention teammates | Comments support @mentions, which notify the person.
  - Mention a teammate in a comment :: Open PRJ-12; Write '@maria please check'; Post => Maria gets a notification
  - Edit own comment :: Click Edit on a comment; Change the text; Save => Comment shows 'edited'
Search | Filter issues with saved queries | Users build filters by status, assignee and label and save them.
  - Save a filter for my open bugs :: Filter by type Bug, assignee me, status open; Click Save filter; Name it => Filter appears in the sidebar
  - Shared filter is visible to the team :: Share the filter; Sign in as a teammate => The filter is listed
Sprints | Plan a sprint from the backlog | Issues are dragged from the backlog into a sprint and the sprint is started.
  - Start a sprint with five issues :: Open Backlog; Drag five issues into Sprint 3; Click Start sprint => Board shows Sprint 3
  - Sprint without issues cannot start :: Create an empty sprint; Click Start sprint => Warning 'Add issues first'
Sprints | Burndown chart for the active sprint | The chart shows remaining story points per day.
  - Burndown drops when an issue is done :: Open Reports; Choose Burndown; Move a 3-point issue to Done => Remaining line drops by 3
Admin | Manage project members and roles | Admins invite people and give them viewer, member or admin roles.
  - Invite a member by email :: Open Project settings; Click Invite; Enter an email; Choose Member => Invitation is listed as pending
  - Viewer cannot edit issues :: Sign in as a viewer; Open an issue => Edit buttons are hidden
Notifications | Email digest of issue updates | Users get a daily email with updates on watched issues.
  - Turn on the daily digest :: Open Notification settings; Enable Daily digest; Save => Setting stays on after reload
""",
    "clinic": """
Appointments | Book an appointment with a doctor | Patients pick a doctor, a free slot and a reason for the visit.
  - Book a slot with a GP :: Open Book visit; Choose Dr Byrne; Pick the first free slot; Enter the reason; Confirm => Appointment appears in Upcoming
  - Taken slot cannot be booked :: Click a greyed slot => The slot cannot be selected
Appointments | Reschedule or cancel an appointment | Changes are allowed until 24 hours before the visit.
  - Move an appointment to another day :: Open Upcoming; Click Reschedule; Pick a new slot => New date is shown
  - Late cancellation is blocked :: Open a visit starting in 3 hours; Click Cancel => Message says to call the clinic
Appointments | Appointment reminders by SMS | Patients get an SMS reminder the day before the visit.
  - Reminder is sent the day before :: Book a visit for tomorrow; Run the reminder job => An SMS is logged for the patient
Records | View lab results | Results are shown with reference ranges; out-of-range values are flagged.
  - Out-of-range value is flagged :: Open Lab results; Open the blood test from May => Cholesterol is marked High
  - Pending results are not shown :: Open Lab results => The test from today is listed as Pending without values
Records | Download visit summaries | Patients download a PDF summary for each past visit.
  - Download the latest visit summary :: Open Past visits; Click Download on the latest visit => A PDF opens
Prescriptions | Request a repeat prescription | Patients request repeats of current medication; the doctor approves.
  - Request a repeat of a current medicine :: Open Prescriptions; Tick Atorvastatin; Click Request repeat => Request is listed as Waiting for doctor
  - Stopped medicine cannot be repeated :: Open Prescriptions => The stopped medicine has no checkbox
Billing | Pay outstanding invoices online | Patients pay clinic invoices by card.
  - Pay an open invoice :: Open Billing; Click Pay on invoice 1042; Complete the card form => Invoice shows Paid
  - Declined card leaves the invoice open :: Pay with a declined test card => Error 'Payment declined' and invoice stays Open
Profile | Manage family members | A parent can add children and book visits for them.
  - Add a child to the account :: Open Family; Click Add member; Enter name and date of birth; Save => Child appears in the list
  - Book a visit for a child :: Open Book visit; Choose the child as patient => Booking shows the child's name
""",
    "chat": """
Messages | Send direct messages | Users send one-to-one messages that arrive in real time.
  - Message arrives without reload :: Sign in as Ann and Ben in two windows; Ann sends 'hello' to Ben => Ben sees 'hello' immediately
  - Empty message is not sent :: Press Enter in an empty message box => Nothing is posted
Messages | Edit and delete own messages | Users edit or delete their messages within 15 minutes.
  - Edit a message just sent :: Hover the message; Click Edit; Change the text; Save => Message shows '(edited)'
  - Old message cannot be edited :: Hover a message from yesterday => The Edit action is missing
Channels | Create public and private channels | Private channels are visible only to invited members.
  - Create a private channel :: Click New channel; Enter a name; Switch Private on; Create => Lock icon is shown next to the channel
  - Private channel hidden from others :: Sign in as a non-member; Browse channels => The private channel is not listed
Channels | Pin important messages in a channel | Pinned messages are listed in the channel details.
  - Pin a message :: Open the message menu; Click Pin => Message appears under Pinned
Files | Share files in conversations | Files up to 25 MB can be attached; images show a preview.
  - Attach an image :: Click the paperclip; Choose photo.png; Send => An image preview appears in the thread
  - File over the size limit is refused :: Attach a 40 MB file => Error 'File is larger than 25 MB'
Search | Search message history | Search by words, sender and date range.
  - Find a message by keyword :: Type 'invoice' in the search bar => Matching messages are highlighted
  - Filter search by sender :: Add from:Ben to the search => Only Ben's messages are shown
Presence | Show online status and do not disturb | Users see who is online; do not disturb mutes notifications.
  - Turn on do not disturb :: Click the avatar; Choose Do not disturb for 1 hour => Status shows a moon icon
Admin | Deactivate a user account | Admins deactivate users; deactivated users cannot sign in.
  - Deactivated user cannot sign in :: Deactivate Ben as admin; Sign in as Ben => Error 'Account deactivated'
""",
    "fitness": """
Workouts | Log a workout with exercises and sets | Users log exercises with sets, reps and weight.
  - Log a strength workout :: Click New workout; Add Squat with 3 sets of 5 at 80 kg; Save => Workout appears in History
  - Negative weight is refused :: Enter -10 as weight => Field shows 'Must be positive'
Workouts | Track runs with GPS | Runs record distance, pace and a route map.
  - Record a 5 km run :: Start a run; Stop after 5 km => Summary shows distance and average pace
  - Paused time is excluded from pace :: Pause the run for two minutes; Finish => Moving time excludes the pause
Goals | Set weekly activity goals | Users set a weekly goal of active minutes; progress is shown as a ring.
  - Set a goal of 150 minutes :: Open Goals; Enter 150 minutes per week; Save => Ring shows 0 of 150
  - Ring fills as workouts are logged :: Log a 30 minute workout => Ring shows 30 of 150
Nutrition | Count calories from meals | Users add foods by search or barcode; the day total updates.
  - Add a meal by barcode :: Open Food diary; Scan a barcode; Add one serving => Day total increases
  - Unknown barcode offers manual entry :: Scan an unknown barcode => Form for a custom food opens
Social | Follow friends and see their activity | Users follow friends and see their workouts in a feed.
  - Follow a friend :: Search for Lena; Click Follow => Lena's workouts appear in the feed
  - Private profiles need approval :: Follow a private profile => Button shows Requested
Devices | Sync data from a smartwatch | Connected watches sync steps and heart rate every hour.
  - Connect a watch :: Open Devices; Click Connect; Approve access => Watch shows Connected with last sync time
  - Disconnect stops syncing :: Click Disconnect => Last sync time no longer updates
Subscription | Upgrade to the premium plan | Premium unlocks training plans; billing is monthly or yearly.
  - Upgrade to yearly premium :: Open Plans; Choose Yearly; Pay => Training plans are unlocked
  - Cancel premium at period end :: Open Subscription; Click Cancel => Premium stays until the end date
""",
}

# Cases that test nothing in the requirement list (smoke checks, housekeeping).
STRAY_CASES = [
    (
        "Application loads without console errors",
        ["Open the start page"],
        "Page renders without errors",
    ),
    ("Footer shows the current version", ["Scroll to the footer"], "Version number is shown"),
    (
        "Help link opens the documentation",
        ["Click Help in the header"],
        "Documentation opens in a new tab",
    ),
    (
        "Cookie banner can be dismissed",
        ["Open the site in a new browser", "Click Accept necessary only"],
        "Banner disappears",
    ),
    (
        "Page title matches the product name",
        ["Open the start page"],
        "Browser tab shows the product name",
    ),
    ("Dark mode toggle switches the theme", ["Click the theme toggle"], "Colours switch to dark"),
    (
        "Language switcher changes the UI language",
        ["Choose Deutsch in the language menu"],
        "Menu labels are in German",
    ),
    (
        "404 page for an unknown address",
        ["Open /does-not-exist"],
        "Not found page with a link home",
    ),
]

PRECONDITIONS = [
    "",
    "",
    "User is signed in.",
    "Test user exists with default data.",
    "Signed in as {persona}.",
    "Feature flag is on in the test environment.",
]

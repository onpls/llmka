# ruff: noqa: E501  (contains an embedded sample document)
"""Observe *implicit* caching — no setup_cache, just a shared prefix reused across runs.

Gemini caches repeated prompt prefixes automatically (on by default for 2.5+/3.x), with
no cache to create or manage and no storage cost. This agent has a large fixed
prefix (system prompt + prefix_messages) but never calls `setup_cache`; each `run()`
re-sends that prefix followed by a new question, so from the second call on the shared
prefix should hit the implicit cache — watch the `cache:` rate climb.

Caveat: implicit hits are best-effort — not guaranteed and often inconsistent (they
depend on timing and load, and any change to the prefix misses). For guaranteed savings
use `setup_cache` (explicit). Requires a prefix over the minimum (4096 tokens on Gemini
3.x); the shared sample document clears it.

Run:  GEMINI_API_KEY=... python examples/implicit_caching.py
"""

import asyncio
import os

from llmka import AgentResult, Message, Model, Provider, Text, create_agent

DOCUMENT = """\
MERIDIAN OUTFITTERS — CUSTOMER KNOWLEDGE BASE (v9)

COMPANY OVERVIEW
Meridian Outfitters designs and sells outdoor equipment for hiking, climbing, paddling,
and winter travel. Founded in Bellingham in 2009, we operate three retail locations and
ship from two warehouses (Reno, Nevada and Ghent, Belgium). Everything we sell is field
tested by our staff guides before it reaches the catalog.

ORDERS AND CHECKOUT
Orders can be placed online, by phone, or in a retail store. Online orders are confirmed
by email within a few minutes; if you do not receive a confirmation, check your spam
folder before contacting support, since filters occasionally divert our receipts. A cart
is held for thirty minutes before inventory is released back to general stock. Guest
checkout is available, but creating an account lets you track shipments and reorder from
your history.

PAYMENT METHODS
We accept Visa, Mastercard, American Express, and Discover, as well as PayPal and store
credit. Cards are authorized at checkout and captured when the order ships, so a pending
authorization may appear before the final charge. We do not store full card numbers; a
tokenized reference is kept so subscriptions and reorders work without re-entering
details. Gift cards can be combined with one other payment method per order.

RETURNS
Unused items in original packaging may be returned within 30 days of delivery with a
receipt or order number. Refunds are issued to the original payment method within five
business days of the warehouse receiving the item. Worn or washed apparel cannot be
returned for hygiene reasons unless it is defective. Climbing hardware and safety gear
(ropes, harnesses, helmets, avalanche transceivers) is final sale once the tamper seal is
broken, because we cannot recertify life-safety equipment after it leaves our control.

EXCHANGES
Exchanges for a different size or color are free within the return window; we cover
outbound shipping on the replacement. If the new item costs more, we charge the
difference; if it costs less, we refund the difference as store credit. To keep the
process quick, start an exchange from the order page rather than returning and reordering.

SHIPPING — DOMESTIC
Within the United States we offer standard (3-5 business days), expedited (2 business
days for an extra fifteen dollars), and overnight (next business day for an extra
thirty-five dollars). Orders over seventy-five dollars ship standard for free. Orders
placed before 1pm Pacific on a business day usually leave the warehouse the same day.

SHIPPING — INTERNATIONAL
We ship to the European Union and the United Kingdom from our Ghent warehouse, which
keeps duties and delivery times reasonable for those regions. Transit is typically five
to nine business days. Import duties and VAT for the UK are collected at checkout so there
are no surprise fees on delivery. We do not currently ship to addresses outside the US,
EU, and UK; a broader rollout is planned but not scheduled.

ORDER TRACKING
A tracking link is emailed when a label is created, which is sometimes a day before the
carrier scans the package. If tracking shows no movement for more than three business
days, contact support and we will open a carrier trace. Signed delivery is required for
orders over five hundred dollars.

WARRANTY — GENERAL
Meridian gear carries a limited lifetime warranty against defects in materials and
workmanship for the original owner. This covers seams that fail, zippers that separate,
buckles that crack, and coatings that peel under normal use. It does not cover ordinary
wear, accidental damage, improper storage, or damage from alterations. Electronics such
as headlamps and GPS units carry a two-year warranty instead of lifetime.

WARRANTY — CLAIMS
To file a claim, send photos of the defect and your order number to the support team. We
will decide between repair, replacement, or store credit, in that order of preference,
because keeping gear in the field is better than replacing it. Turnaround for repairs is
usually two to three weeks depending on season; claims spike after the spring thaw and
the first snowfall.

REPAIRS OUT OF WARRANTY
We repair our own products and many competitors' products for a fee even when the
warranty does not apply. Common jobs include zipper replacement, patch work on shells,
and re-lofting down insulation. Send an inquiry with photos for a quote before shipping
anything.

PRODUCT CARE — SHELLS AND INSULATION
Waterproof-breathable shells should be washed with a technical cleaner, never regular
detergent, and the durable water repellent finish should be reactivated with heat from a
dryer on low or a warm iron through a cloth. Down insulation should be stored loosely in a
large breathable sack, not compressed, so the loft survives the off-season. Synthetic
insulation is more forgiving but still lasts longer when stored uncompressed.

PRODUCT CARE — FOOTWEAR
Leather boots should be cleaned of grit after each trip and conditioned a few times a
season; salt from winter roads is especially corrosive to stitching. Do not dry boots on
a radiator or by a fire, as high heat cracks leather and delaminates soles. Resoling is
available for our welted models and extends boot life by years.

ACCOUNTS AND PASSWORDS
You can reset your password from the account page using the "Forgot password" link, which
emails a one-time reset that expires in an hour. If you no longer have access to your
email, support can verify your identity with a recent order number and the billing zip
code. We never ask for your password over the phone or by email.

PRIVACY
We collect only what we need to fulfill orders and improve fit recommendations. We do not
sell personal data. You can request an export or deletion of your data from the privacy
settings page; deletion is processed within thirty days, except for records we are
legally required to retain for tax and fraud purposes.

LOYALTY PROGRAM
Summit members earn two points per dollar and get early access to seasonal drops. Points
never expire while an account is active, and one hundred points convert to five dollars of
store credit. Membership is free; there is no paid tier.

GIFT CARDS
Digital gift cards are delivered by email and can be scheduled for a future date. They do
not expire and are not redeemable for cash except where required by law. A lost gift card
can be reissued if you have the original order number.

PRICE ADJUSTMENTS
If an item you bought goes on sale within fourteen days of your purchase, we will refund
the difference as store credit on request. This does not apply to doorbuster or
clearance-only events, which are marked as final price.

SUSTAINABILITY
We run a trade-in program for used Meridian gear; serviceable items are cleaned and resold
through our Renewed collection, and the rest is recycled through textile partners. Trade-in
credit depends on condition and is applied as store credit.

SUPPORT CHANNELS AND HOURS
Support is available by chat and email Monday through Friday, 9am to 6pm Eastern, and by
phone during the same hours. Chat has the shortest wait outside of holiday weeks. For
urgent field issues with safety equipment, the warranty line is monitored on weekends
during peak season.

SUBSCRIPTIONS AND AUTO-SHIP
Consumables such as fuel canisters, water treatment tablets, energy gels, and boot wax can
be placed on auto-ship at intervals of one, two, or three months. Subscriptions can be
paused, skipped, or cancelled at any time from the account page, and we email a reminder
three days before each shipment so nothing arrives unexpectedly. Subscription orders earn
double loyalty points and always ship free regardless of order size.

BACKORDERS AND RESTOCKS
When an item sells out you can join its restock list and we will email you once, the moment
it returns, without automatically reserving a unit. Popular seasonal items sometimes
backorder; in that case checkout shows the expected ship date and your card is not captured
until the item leaves the warehouse. If a backorder slips more than two weeks past its
estimate, we notify you and offer to cancel for a full release of the authorization.

CANCELLATIONS AND CHANGES
An order can be cancelled or edited only before it enters the packing queue, which is
usually within an hour of placement. After that point the fastest path is to accept
delivery and start a return or exchange. Address changes follow the same rule; if the label
has printed we can sometimes intercept the package with the carrier for a small fee, but it
is not guaranteed.

DAMAGED OR MISSING ITEMS
If an order arrives damaged in transit, photograph the box and contents before discarding
anything and contact support within seven days; we file the carrier claim on your behalf
and send a replacement immediately rather than waiting for the claim to resolve. If an item
is missing from a multi-item shipment, check whether the order split into two boxes, since
warehouse capacity sometimes divides an order, before reporting the shortage.

FIT AND SIZING
Our size charts list body measurements rather than garment measurements, so measure your
chest, waist, hip, and inseam and compare to the chart rather than guessing from your usual
size. Footwear runs true to length but varies in volume by last; the product page notes
whether a model runs low, medium, or high volume. When you are between sizes, size up for
layering pieces and size down for base layers meant to fit close.

TENTS
Our tents are rated by season and by capacity, and the stated capacity assumes sleepers
using standard pads without extra gear inside. Three-season tents prioritize ventilation
and weight; four-season tents add pole strength and reduced mesh for snow loading. Seam
sealing is factory applied, but we recommend re-sealing high-wear seams after a few years
of heavy use.

SLEEPING BAGS AND PADS
Temperature ratings follow the EN and ISO standard, which lists a comfort rating and a
lower limit; choose by the comfort rating if you sleep cold. Down bags pack smaller and
last longer but lose insulation when wet unless treated; synthetic bags keep warming when
damp and cost less. A sleeping pad's R-value measures insulation from the ground, and
ground heat loss is the most common reason a properly rated bag still sleeps cold.

BACKPACKS AND FITTING
Pack capacity is measured in liters, and the right size depends on trip length and how
compact your other gear is more than on your body. Fit is set by torso length, not height,
so measure from the base of your neck to the top of your hip bones and match the frame
size. A hip belt should carry roughly eighty percent of the load; if the weight sits on
your shoulders, the belt is too high or the torso length is wrong.

STOVES AND FUEL
Canister stoves are simple and light but lose output in cold and at altitude; liquid-fuel
stoves handle winter and international fuel better at the cost of weight and maintenance. We
cannot ship fuel canisters by air, so they travel by ground only and cannot be included in
expedited or international orders. Empty canisters should be recycled, not thrown in
household trash.

AVALANCHE SAFETY GEAR
A transceiver, probe, and shovel are a system and should be practiced with, not just
purchased. Transceivers must be kept in send mode when traveling and switched to search
only during a rescue; we include a quick-start card, but formal avalanche education is
strongly recommended and beyond the scope of any product manual. Because this is
life-safety equipment, it is final sale once the seal is broken.

NAVIGATION AND ELECTRONICS
Handheld GPS units and satellite messengers require an active subscription from the device
maker for their two-way and SOS features; that subscription is separate from anything
Meridian sells. Keep firmware current before a trip, and carry a paper map and compass as a
backup, since batteries fail in cold weather faster than most people expect.

RENTALS
Select retail locations rent tents, packs, snowshoes, and avalanche kits by the day or
week, which is a good way to try a category before buying. Rental fees can be applied
toward a purchase of the same category within thirty days. Rentals are inspected on return,
and damage beyond normal wear is billed to the card on file.

GUIDED TRIPS AND CLINICS
We run free in-store clinics on map reading, layering, and stove maintenance, and partner
with local guides for paid day trips. Clinic schedules are posted on each store's page.
Trip bookings are handled by the guide services directly; Meridian only lists them.

PRO AND B2B PROGRAM
Certified guides, instructors, and search-and-rescue members qualify for our Pro program
with discounted pricing in exchange for field feedback. Wholesale accounts for retailers
and outfitters have separate terms, minimum orders, and net payment; contact the B2B desk
rather than ordering through the consumer site.

FRAUD AND ACCOUNT SECURITY
We monitor for unusual activity and may hold an order for verification, which can delay
shipping by a day. We will only ever contact you from an address ending in our official
domain, and we never request a password, full card number, or a gift-card code to "verify"
an account. If you receive such a request, report it to support and do not reply.

ACCESSIBILITY
Our site targets WCAG 2.2 AA, and support can place an order by phone for anyone who has
trouble with the online checkout. Product pages include text descriptions of technical
features so that fit and function are clear without relying on images alone.

HOLIDAY DEADLINES
Cutoff dates for guaranteed delivery by major holidays are posted each season on the
shipping page. Carriers slow down in late December, so expedited service is the safer
choice in the final week, and overnight is the only guaranteed option on the last two
business days before a holiday.

STORE PICKUP
Items in stock at a retail location can be reserved online for in-store pickup, usually
ready within two hours during business hours. We hold pickups for five days before
returning the stock to the floor. Bring the pickup email and a photo ID; someone else can
collect on your behalf if you add their name to the order in advance.

DISCOUNT PROGRAMS
We offer verified discounts for active-duty military, veterans, first responders, and
full-time students through a third-party verification service at checkout. These discounts
apply to full-price items and cannot be stacked with clearance pricing or Pro program
rates. Verification is per person, not per order, and lasts a year before you re-verify.

GIFT SERVICES
Gift wrapping is available for a small fee and includes a handwritten note; wrapped items
ship without a packing slip so no prices are visible. You can ship different items in one
order to different addresses by splitting the order at checkout, which is handy for group
gifts and trip resupply drops.

WARRANTY REGISTRATION
Registering a product is optional but speeds up any future claim because we already have
your purchase on file. Registration also lets us reach you directly if a safety recall is
issued for a specific lot, which is the fastest way to hear about one. You can register
from the account page using the order number.

RECALLS
When a manufacturer issues a recall we post a notice on the affected product pages, email
registered owners, and provide free return shipping plus a replacement or refund. Do not
continue using recalled safety equipment; the risk is not worth the inconvenience of
waiting for a replacement.

COUNTERFEIT WARNING
Meridian products sold through unauthorized marketplaces are frequently counterfeit and
carry no warranty, even if they look identical. Buy from our site or an authorized dealer
listed on our stockist page to be sure your gear is genuine and covered. Counterfeit safety
equipment is especially dangerous because it is not certified.

BATTERY AND CANISTER DISPOSAL
Lithium batteries should be recycled at a proper drop-off, not placed in household trash or
curbside recycling, where they cause fires. We accept used headlamp batteries for recycling
at any retail location. Fuel canisters must be fully empty before recycling; many models
include a puncture tool for safe venting.

CUSTOM AND GROUP ORDERS
Clubs, schools, and expeditions can request bulk pricing and optional embroidery on packs
and jackets through the group orders desk. Lead times for customization run two to four
weeks depending on volume and season, so plan trip orders well ahead of a departure date.

NEWSLETTER AND CATALOG
Our email newsletter covers restocks, trip reports, and care tips, and you can unsubscribe
from any message. A printed seasonal catalog is available on request and is also published
as an accessible digital edition on the site.

INTERNATIONAL RETURNS
Returns from the European Union and the United Kingdom go back to the Ghent warehouse using
a prepaid label we email on request. Refunds include the VAT that was collected at
checkout. Because customs processing adds time, allow up to three weeks from the day you
ship for an international refund to complete, and keep the drop-off receipt until it does.

TAX AND EXEMPTIONS
Sales tax is calculated by destination at checkout. Qualifying tax-exempt organizations can
upload their certificate to their account for automatic exemption on future orders; a
one-time order can be corrected by support with a certificate on file. We cannot refund tax
without valid exemption documentation.

FINANCING
Orders above a threshold can be split into interest-free installments through our financing
partner, decided at checkout by a soft credit check that does not affect your score.
Missing an installment is handled by the partner, not by Meridian, and does not affect your
Meridian account standing or warranty.

TRAIL ETIQUETTE AND LEAVE NO TRACE
While not a product policy, we include guidance because gear and stewardship go together:
pack out everything you pack in, camp on durable surfaces, keep food secured from wildlife,
and yield to uphill hikers on narrow trails. Our staff can recommend local regulations and
permit requirements for popular areas.

WATER TREATMENT CARE
Filters must be cleaned and dried between trips or they clog and harbor growth; most of our
pump and squeeze filters can be back-flushed with clean water. Never let a filter freeze
with water inside, since ice cracks the internal element invisibly and it will no longer be
safe even though it looks intact. Chemical treatments and UV purifiers are better choices
for winter travel.

ROPE CARE
Climbing ropes should be kept out of prolonged sunlight, away from chemicals and battery
acid, and washed with plain water and a rope-specific soap when gritty. Retire a rope after
a hard fall, obvious core damage, or the age limit in the manufacturer's guidance, whichever
comes first. When in doubt about a life-safety item, retire it; a rope is cheaper than the
alternative.

CORPORATE AND BULK GIFTING
Companies can order branded gear in volume with custom embroidery and consolidated
invoicing through the B2B desk. Gift recipients can exchange sizes directly with us using a
gift receipt code, so the buyer does not have to coordinate every swap.
"""

PREFIX_MESSAGES = [
    Message.user(f"Reference document:\n{DOCUMENT}"),
    Message.assistant("Understood. I'll answer questions using this document."),
]

QUESTIONS = [
    "How long is the return window?",
    "Do you ship express, and how much extra?",
    "What does the warranty cover?",
    "What are the support hours?",
]


def answer_text(result: AgentResult) -> str:
    """The latest assistant text from the transcript."""
    for msg in reversed(result.contents):
        if msg.role == "assistant":
            texts = [p.text for p in msg.parts if isinstance(p, Text)]
            if texts:
                return " ".join(texts)
    return "(no text answer)"


async def main() -> None:
    agent = create_agent(
        provider=Provider.GEMINI,
        api_key=os.environ["GEMINI_API_KEY"],
        model=Model.WORKHORSE,
        tools=[],
        terminators=[],
        system_prompt="Answer using only the reference document.",
        prefix_messages=PREFIX_MESSAGES,
        reasoning_effort=None,
        max_steps=1,
        timeout_seconds=90.0,
    )
    # No setup_cache() — the shared prefix relies on implicit caching alone.
    print(f"shared prefix: {await agent.count_tokens(PREFIX_MESSAGES)} tokens\n")

    for q in QUESTIONS:  # first call is cold; later calls should hit the implicit cache
        result = await agent.run([Message.user(q)])
        print(f"Q: {q}")
        print(f"A: {answer_text(result)}")
        print(
            f"   cached {result.cached_tokens}/{result.input_tokens} tokens "
            f"({result.cache_rate:.0%})  cost: ${result.cost_usd:.5f}\n"
        )


if __name__ == "__main__":
    asyncio.run(main())

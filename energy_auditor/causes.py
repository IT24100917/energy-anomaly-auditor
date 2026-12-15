"""What each kind of abnormal period usually means, and what to inspect.

IMPORTANT: a single electricity meter cannot prove a cause. These are the usual explanations for each *pattern*, ordered
as an inspection checklist. The report says so. Sub-metering, BMS logs, weather and occupancy data would narrow them down.
"""
from __future__ import annotations

# group -> (label, colour used in charts)
GROUPS = {
    'waste': ('Possible avoidable consumption', '#d9480f'),
    'operations': ('Equipment / operations', '#e8a317'),
    'data': ('Metering / data problem', '#6c5ce7'),
    'expected': ('Probably expected', '#2f9e44'),
    'unknown': ('Unclear', '#868e96'),
}

CAUSES = {
    'AFTER_HOURS_LOAD': {
        'label': 'After-hours / out-of-schedule load', 'group': 'waste',
        'meaning': 'Consumption stayed high during hours when this building is normally quiet (nights, weekends or holidays).',
        'likely': ['Air-conditioning, chillers or fans running outside their schedule, or manually overridden',
                   'Lighting, IT or process equipment left on',
                   'A failed or changed time-clock / BMS schedule',
                   'Cleaning, maintenance or an event that was not planned for',
                   'A new load that runs around the clock'],
        'checks': ['Compare the period with BMS / HVAC schedules and any manual-override log',
                   'Visit or check access logs for that time of day: who was on site, what was running?',
                   'Check equipment that depends on timers (time-clocks, thermostats, lighting controls)',
                   'If it repeats at the same time every week, treat it as a schedule problem, not a one-off']},
    'SUSTAINED_HIGH': {
        'label': 'Sustained high consumption / raised base load', 'group': 'waste',
        'meaning': 'Consumption was above normal for many hours in a row, so something drew extra power continuously.',
        'likely': ['A valve, damper or economiser stuck open, or heating and cooling fighting each other',
                   'A chiller, compressor or pump running non-stop or short-cycling',
                   'A refrigeration or cooling-plant fault (a cooling fault in a telecom or data room raises load for days)',
                   'New equipment added without anyone noticing',
                   'An electrical fault or leakage'],
        'checks': ['Compare night-time (base) load before and during the period: did the floor rise?',
                   'Check chiller / compressor run-hours, alarms and set-points',
                   'Look for equipment commissioned or moved around the start date',
                   'Inspect plant that should cycle on and off but is running continuously']},
    'SHORT_HIGH': {
        'label': 'Short period of higher-than-normal consumption', 'group': 'waste',
        'meaning': 'Consumption rose above the normal range for a few hours while the building was in normal use.',
        'likely': ['Unusually hot or humid weather raising the cooling load',
                   'More people, an event or extra shifts',
                   'Equipment test runs or commissioning',
                   'Cooling set-points changed'],
        'checks': ['Compare with outdoor temperature: a heatwave explains it without any fault',
                   'Check the event / shift calendar and any test-run records',
                   'Check recent changes to set-points or schedules']},
    'SPIKE': {
        'label': 'Short spike', 'group': 'operations',
        'meaning': 'One to three hours well above normal, then back to normal.',
        'likely': ['Equipment start-up surge, or machines restarting together after a power cut (battery recharge, chillers)',
                   'A planned test (generator, fire pump, UPS)',
                   'A metering glitch or CT / logger error'],
        'checks': ['Look for a power cut, generator test or maintenance visit just before it',
                   'Check whether other meters show the same spike (if not, suspect the meter)',
                   'Check the logger for communication or time-sync errors']},
    'DROPOUT': {
        'label': 'Power loss or metering dropout', 'group': 'data',
        'meaning': 'The meter read zero (or almost zero) while the building normally uses power. This is a power cut or a '
                   'metering / communication failure, not a real saving.',
        'likely': ['A grid outage (the site may have run on a generator or battery that is metered elsewhere)',
                   'Meter, CT or logger failure, or a communication gap filled with zeros',
                   'A meter reset or replacement'],
        'checks': ['Check outage logs and generator run-hours for that time',
                   'Compare the recorded data with the meter display and the utility bill',
                   'Check logger / AMR communication logs',
                   'Treat the period as missing data when calculating totals or savings']},
    'STUCK_READING': {
        'label': 'Stuck or repeated reading', 'group': 'data',
        'meaning': 'The reading did not change for hours. Real consumption almost never repeats exactly.',
        'likely': ['A frozen meter or logger',
                   'Values estimated by the utility when no real reading was available',
                   'A pulse-counter or communication fault; data copied forward by an export',
                   'Very coarse meter resolution (whole kWh) at a low, steady load'],
        'checks': ['Compare with the physical meter display for the same period',
                   'Check logger / AMR communication status and ask the utility whether the values were estimated',
                   'If the meter only reports whole kWh and the load is small and steady, repeated values can be normal']},
    'SCHEDULE_SHIFT': {
        'label': 'Operating schedule shifted', 'group': 'operations',
        'meaning': 'The usual daily pattern is intact, but it started and ended hours earlier or later than normal.',
        'likely': ['Time-clock or BMS clock drift, or a reset after a power cut',
                   'A changed or overridden schedule, or different working hours (seasonal hours, shift changes, holiday hours)',
                   'A clock or time-zone error in the meter data'],
        'checks': ['Check BMS / time-clock settings and time synchronisation',
                   'Ask the site whether working hours changed',
                   'Check the meter clock against a trusted time source']},
    'REDUCED_LOAD': {
        'label': 'Reduced consumption', 'group': 'operations',
        'meaning': 'Consumption was below normal but not zero: part of the load was off.',
        'likely': ['Plant or equipment off, tripped or failed (a possible loss of service)',
                   'Partial closure, or lower occupancy',
                   'Load moved to another meter or supply (generator, solar)',
                   'A real saving from a recent measure'],
        'checks': ['Check for tripped breakers, failed equipment or comfort / service complaints at that time',
                   'Check whether another meter or supply picked up the load',
                   'If it was intentional, record it as a saving']},
    'HOLIDAY_CLOSURE': {
        'label': 'Looks like a closure or holiday', 'group': 'expected',
        'meaning': 'Consumption looked like a non-working day, but on a weekday.',
        'likely': ['A public holiday or company closure', 'A planned shutdown'],
        'checks': ['Check the holiday / closure calendar',
                   'Set the holiday country (holiday_country, e.g. LK) so such days are treated as holidays automatically']},
    'ERRATIC': {
        'label': 'Unstable / erratic consumption', 'group': 'operations',
        'meaning': 'Consumption swung both above and below normal during the period.',
        'likely': ['Equipment hunting or short-cycling (an unstable control loop)',
                   'An intermittent fault or loose connection',
                   'Switching between grid and generator',
                   'Intermittent loads'],
        'checks': ['Look at controller trends (valve / damper positions, set-points)',
                   'Check for rapid on / off cycling of compressors and chillers',
                   'Check supply switching logs']},
    'UNCLASSIFIED': {
        'label': 'Unusual, cause not clear', 'group': 'unknown',
        'meaning': 'Flagged as abnormal, but the pattern does not match a known signature.',
        'likely': ['Several small effects combining', 'A cause that needs more data than one meter provides'],
        'checks': ['Inspect the chart for the period', 'Compare with other meters, BMS data, weather and occupancy']},
}

# plain-language text for the features the model uses; calendar features are skipped (they do not explain anything)
DRIVER_TEXT = {
    'one_flag': 'the reading is exactly 1 (a typical placeholder value)',
    'zero_flag': 'the reading is zero',
    'flat_run': 'the reading stayed identical for many hours in a row',
    'dev_hour_of_week': "far from this building's usual level for this hour of the week",
    'diff_week': 'very different from the same hour last week',
    'lead_diff_168': 'very different from the same hour next week',
    'diff_24': 'very different from the same hour yesterday',
    'lead_diff_24': 'very different from the same hour tomorrow',
    'diff_1': 'a sudden jump from the previous hour',
    'diff_2': 'a sharp change over the previous two hours',
    'lead_diff_1': 'a sharp change in the next hour',
    'lead_diff_2': 'a sharp change over the next two hours',
    'bld_z': "unusual compared with this building's overall level",
    'bld_ratio_median': "far from this building's typical level",
    'dev_roll24': 'far from the previous 24 hours',
    'ctx_dev24': 'far from the 24 hours around it',
    'fut_dev24': 'far from the following 24 hours',
    'y': 'an unusual absolute consumption level',
    'roll24_mean': 'an unusual 24-hour average',
    'roll24_std': 'unusually stable or unstable over the last 24 hours',
    'roll168_mean': 'an unusual weekly average',
}
CALENDAR_FEATURES = {'hour', 'dow', 'month', 'weekend'}


def driver_text(feature: str) -> str:
    if feature in DRIVER_TEXT:
        return DRIVER_TEXT[feature]
    if feature.startswith('lag_'):
        return f'an unusual reading {feature[4:]} hours earlier'
    return f'an unusual value of {feature}'

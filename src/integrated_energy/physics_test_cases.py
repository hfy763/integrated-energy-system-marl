"""Fixed action schedule for the standalone 24-hour component test."""


TEST_COMMUNITY = "office_community"
TEST_BUILDINGS = (
    "small_office_building",
    "medium_office_building",
)


STAGES = (
    {
        "id": 1,
        "start_step": 1,
        "end_step": 2,
        "object": "Building HVAC",
        "action": "cooling -0.5",
        "short_label": "HVAC cool",
        "building_action": (-0.5, 0.0, 0.0, 0.0),
        "community_action": (0.0, 0.0, 0.0, 0.0),
    },
    {
        "id": 2,
        "start_step": 3,
        "end_step": 4,
        "object": "Building HVAC",
        "action": "heating +0.5",
        "short_label": "HVAC heat",
        "building_action": (0.5, 0.0, 0.0, 0.0),
        "community_action": (0.0, 0.0, 0.0, 0.0),
    },
    {
        "id": 3,
        "start_step": 5,
        "end_step": 6,
        "object": "Building battery",
        "action": "charge 1.0",
        "short_label": "Batt chg",
        "building_action": (0.0, 1.0, 0.0, 0.0),
        "community_action": (0.0, 0.0, 0.0, 0.0),
    },
    {
        "id": 4,
        "start_step": 7,
        "end_step": 8,
        "object": "Building battery",
        "action": "discharge 1.0",
        "short_label": "Batt dis",
        "building_action": (0.0, -1.0, 0.0, 0.0),
        "community_action": (0.0, 0.0, 0.0, 0.0),
    },
    {
        "id": 5,
        "start_step": 9,
        "end_step": 10,
        "object": "Building thermal storage",
        "action": "charge 0.5",
        "short_label": "Tank chg",
        "building_action": (0.0, 0.0, 0.5, 0.0),
        "community_action": (0.0, 0.0, 0.0, 0.0),
    },
    {
        "id": 6,
        "start_step": 11,
        "end_step": 12,
        "object": "Building thermal storage",
        "action": "discharge 0.5",
        "short_label": "Tank dis",
        "building_action": (0.0, 0.0, 0.0, 0.5),
        "community_action": (0.0, 0.0, 0.0, 0.0),
    },
    {
        "id": 7,
        "start_step": 13,
        "end_step": 14,
        "object": "Community public battery",
        "action": "charge 1.0",
        "short_label": "Comm batt chg",
        "building_action": (0.0, 0.0, 0.0, 0.0),
        "community_action": (1.0, 0.0, 0.0, 0.0),
    },
    {
        "id": 8,
        "start_step": 15,
        "end_step": 16,
        "object": "Community public battery",
        "action": "discharge 1.0",
        "short_label": "Comm batt dis",
        "building_action": (0.0, 0.0, 0.0, 0.0),
        "community_action": (-1.0, 0.0, 0.0, 0.0),
    },
    {
        "id": 9,
        "start_step": 17,
        "end_step": 18,
        "object": "Community public thermal storage",
        "action": "charge 0.5",
        "short_label": "Comm tank chg",
        "building_action": (0.0, 0.0, 0.0, 0.0),
        "community_action": (0.0, 0.5, 0.0, 0.0),
    },
    {
        "id": 10,
        "start_step": 19,
        "end_step": 20,
        "object": "Community DHW allocation",
        "action": "allocate 0.5 to both buildings",
        "short_label": "DHW alloc",
        "building_action": (0.0, 0.0, 0.0, 0.0),
        "community_action": (0.0, 0.0, 0.5, 0.5),
    },
    {
        "id": 11,
        "start_step": 21,
        "end_step": 24,
        "object": "All controllable components",
        "action": (
            "HVAC cooling -0.5, building battery charge 1.0, "
            "building tank charge 0.5, community battery charge 1.0, "
            "community tank charge 0.5, DHW allocation 0.5"
        ),
        "short_label": "Coop",
        "building_action": (-0.5, 1.0, 0.5, 0.0),
        "community_action": (1.0, 0.5, 0.5, 0.5),
    },
)


def stage_for_step(step: int) -> dict:
    for stage in STAGES:
        if stage["start_step"] <= step <= stage["end_step"]:
            return stage
    raise ValueError(f"No physics-test stage defined for step {step}.")

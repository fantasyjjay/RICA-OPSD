from agent_system.environments.env_manager import parse_gamefile, set_gamefile


def test_set_gamefile_restores_reset_values_for_step_infos():
    reset_infos = [
        {"extra.gamefile": "./data/train/pick_and_place/task-0/game.tw-pddl"},
        {"extra.gamefile": "./data/train/pick_heat_then_place_in_recep/task-1/game.tw-pddl"},
    ]
    gamefiles = parse_gamefile(reset_infos)
    step_infos = [{"won": 0}, {"won": 0, "extra.gamefile": None}]

    restored = set_gamefile(step_infos, gamefiles)

    assert parse_gamefile(restored) == gamefiles


def test_set_gamefile_keeps_a_nonempty_step_value():
    step_infos = [{"extra.gamefile": "./new/game.tw-pddl"}]

    restored = set_gamefile(step_infos, ["./reset/game.tw-pddl"])

    assert restored[0]["extra.gamefile"] == "./new/game.tw-pddl"

from __future__ import annotations

import math


def db_to_gain(db: float) -> float:
    return 10 ** (db / 20)


def duck_gain_at(time_value: float, regions: list[tuple[float, float]], normal_db: float = -12,
                 dialogue_db: float = -26, attack: float = 0.2, release: float = 0.7) -> float:
    normal, ducked = db_to_gain(normal_db), db_to_gain(dialogue_db)
    gain = normal
    for start, end in regions:
        if start <= time_value <= end:
            candidate = ducked
        elif start - attack <= time_value < start:
            ratio = (time_value - (start - attack)) / max(attack, 1e-6)
            candidate = normal + (ducked - normal) * ratio
        elif end < time_value <= end + release:
            ratio = (time_value - end) / max(release, 1e-6)
            candidate = ducked + (normal - ducked) * ratio
        else:
            continue
        gain = min(gain, candidate)
    return gain


def duck_volume_expression(regions: list[tuple[float, float]], normal_db: float = -12,
                           dialogue_db: float = -26, attack: float = 0.2, release: float = 0.7) -> str:
    normal, ducked = db_to_gain(normal_db), db_to_gain(dialogue_db)
    expression = f"{normal:.8f}"
    for start, end in reversed(regions):
        attack_start, release_end = max(0, start - attack), end + release
        ramp_down = f"{normal:.8f}+({ducked:.8f}-{normal:.8f})*(t-{attack_start:.4f})/{max(attack,1e-6):.4f}"
        ramp_up = f"{ducked:.8f}+({normal:.8f}-{ducked:.8f})*(t-{end:.4f})/{max(release,1e-6):.4f}"
        expression = (f"if(between(t,{attack_start:.4f},{start:.4f}),{ramp_down},"
                      f"if(between(t,{start:.4f},{end:.4f}),{ducked:.8f},"
                      f"if(between(t,{end:.4f},{release_end:.4f}),{ramp_up},{expression})))")
    return expression


def mix_diagnostics(duration: float, regions: list[tuple[float, float]], music_duration: float,
                    normal_db: float = -12, dialogue_db: float = -26, step: float = .1) -> dict:
    speech_gains, outside_gains = [], []
    time_value = 0.0
    while time_value < min(duration, music_duration):
        gain = duck_gain_at(time_value, regions, normal_db, dialogue_db)
        if any(start <= time_value <= end for start, end in regions):
            speech_gains.append(gain)
        else:
            outside_gains.append(gain)
        time_value += step
    average_db = lambda values: 20 * math.log10(max(sum(values) / len(values), 1e-9)) if values else None
    return {"timeline_duration": duration, "speech_duration": sum(end - start for start, end in regions),
            "ducked_duration": sum(end - start for start, end in regions),
            "music_coverage": min(duration, music_duration), "duck_regions": len(regions),
            "average_music_gain_db_during_speech": round(average_db(speech_gains), 3) if speech_gains else None,
            "average_music_gain_db_outside_speech": round(average_db(outside_gains), 3) if outside_gains else None}

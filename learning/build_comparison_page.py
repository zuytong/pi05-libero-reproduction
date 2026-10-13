"""Embed verified study measurements and compact goal histories in a local lesson."""

import json
import pathlib


def main():
    root=pathlib.Path(__file__).resolve().parent
    summary=json.loads((root/"comparison-summary.json").read_text(encoding="utf-8"))
    data={"conditions":summary["conditions"],"moka":{}}
    for condition in summary["conditions"]:
        k=condition["replan_steps"]
        episodes={row["trial_id"]:dict(row,goal_events=[]) for row in condition["moka_episodes"]}
        for line in (root/("comparison_results/k%d/steps.jsonl"%k)).read_text(encoding="utf-8").splitlines():
            row=json.loads(line)
            if row["task_id"]!=8:
                continue
            episode=episodes[row["trial_id"]]
            events=episode["goal_events"]
            if not row["controlled"]:
                episode["settled_goals"]=row["goals"]
                continue
            if not events:
                events.append([0,episode["settled_goals"]])
            if events[-1][1]!=row["goals"]:
                events.append([row["control_step"],row["goals"]])
        data["moka"][k]=episodes
    template=(root/"comparison_template.html").read_text(encoding="utf-8")
    encoded=json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    document=template.replace("/* STUDY_DATA */",encoded)
    assert "/* STUDY_DATA */" not in document
    (root/"03_Comparison.html").write_text(document,encoding="utf-8")
    print(json.dumps({"output":str(root/"03_Comparison.html"),"moka_episodes":15}))


if __name__=="__main__":
    main()

"""Render standalone study figures using the existing simulation environment."""

import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=pathlib.Path,required=True)
    args=parser.parse_args()
    root=args.root
    output=root/"figures"
    output.mkdir(exist_ok=True)
    progress=json.loads((root/"progress.json").read_text(encoding="utf-8"))
    assert progress["status"]=="complete"
    runs={row["replan_steps"]:row for row in progress["runs"]}
    conditions=[1,5,10]
    episodes={k:[json.loads(line) for line in (root/("k%d"%k)/"episodes.jsonl").read_text(encoding="utf-8").splitlines()]
              for k in conditions}
    colors=["#4078b4","#208774","#a37a25"]
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                         "figure.facecolor":"white","savefig.facecolor":"white"})
    figure,axes=plt.subplots(1,3,figsize=(13.5,4.5),constrained_layout=True)
    values=[[sum(row["success"] for row in episodes[k]) for k in conditions],
            [sum(row["requests"] for row in episodes[k]) for k in conditions],
            [runs[k]["evaluation_seconds"]/60 for k in conditions]]
    labels=["Successes / 50 episodes","Model requests","Evaluation wall time (minutes)"]
    for index,(axis,value,label) in enumerate(zip(axes,values,labels)):
        bars=axis.bar(range(3),value,color=colors,width=.62)
        axis.set_xticks(range(3))
        axis.set_xticklabels(["k=1","k=5","k=10"])
        axis.set_ylabel(label)
        axis.set_ylim(0,50 if index==0 else max(value)*1.2)
        axis.grid(axis="y",alpha=.2)
        axis.set_axisbelow(True)
        for bar,number in zip(bars,value):
            axis.text(bar.get_x()+bar.get_width()/2,number+.015*axis.get_ylim()[1],
                      str(number) if index<2 else "%.2f"%number,ha="center",va="bottom",weight="bold")
    figure.suptitle("Same checkpoint and 50 initial states; replan prefix length k varies",fontsize=13)
    for extension in ["png","svg"]:
        figure.savefig(str(output/("comparison_overview."+extension)),dpi=170)
    plt.close(figure)
    request_minutes=[]
    environment_minutes=[]
    other_minutes=[]
    for k in conditions:
        folder=root/("k%d"%k)
        requests=[json.loads(line) for line in (folder/"requests.jsonl").read_text(encoding="utf-8").splitlines()]
        rpc=sum(row["seconds"] for row in requests)
        environment=sum(row["environment_seconds"] for row in episodes[k])
        other=runs[k]["evaluation_seconds"]-rpc-environment
        assert other>=0
        request_minutes.append(rpc/60)
        environment_minutes.append(environment/60)
        other_minutes.append(other/60)
    figure,axis=plt.subplots(figsize=(8,5),constrained_layout=True)
    base=np.zeros(3)
    for values,label,color in [(request_minutes,"Client model requests (includes first compile)","#4078b4"),
                               (environment_minutes,"Environment stepping and observation rendering","#7b8c9f"),
                               (other_minutes,"Setup, processing, video, and recording remainder","#d2a04d")]:
        axis.bar(range(3),values,bottom=base,label=label,color=color,width=.62)
        base+=np.asarray(values)
    axis.set_xticks(range(3))
    axis.set_xticklabels(["k=1","k=5","k=10"])
    axis.set_ylabel("Evaluation wall time (minutes)")
    axis.set_title("Fewer model calls do not remove environment and recording costs")
    axis.legend(fontsize=8,loc="upper right")
    axis.set_ylim(0,max(base)*1.23)
    axis.grid(axis="y",alpha=.15)
    axis.set_axisbelow(True)
    for extension in ["png","svg"]:
        figure.savefig(str(output/("wall_time_breakdown."+extension)),dpi=170)
    plt.close(figure)
    counts=np.array([[sum(row["success"] for row in episodes[k] if row["task_id"]==task)
                     for k in conditions] for task in range(10)])
    figure,axis=plt.subplots(figsize=(6.5,7),constrained_layout=True)
    axis.imshow(counts,vmin=0,vmax=5,cmap="Blues",aspect="auto")
    axis.set_xticks(range(3))
    axis.set_xticklabels(["k=1","k=5","k=10"])
    axis.set_yticks(range(10))
    axis.set_yticklabels(["task %02d%s"%(task," (moka pots)" if task==8 else "") for task in range(10)])
    for task in range(10):
        for column in range(3):
            axis.text(column,task,"%d / 5"%counts[task,column],ha="center",va="center",
                      color="white" if counts[task,column]>=4 else "#24415f")
    axis.set_title("Per-task successes: only five initial states each")
    for extension in ["png","svg"]:
        figure.savefig(str(output/("task_successes."+extension)),dpi=170)
    plt.close(figure)
    figure,axes=plt.subplots(3,5,figsize=(17,7),constrained_layout=True)
    for row_index,k in enumerate(conditions):
        traces={trial:[] for trial in range(5)}
        for line in (root/("k%d"%k)/"steps.jsonl").read_text(encoding="utf-8").splitlines():
            row=json.loads(line)
            if row["task_id"]==8 and row["controlled"]:
                traces[row["trial_id"]].append(row["goals"])
        for trial in range(5):
            axis=axes[row_index,trial]
            episode=next(row for row in episodes[k] if row["task_id"]==8 and row["trial_id"]==trial)
            states=np.asarray(traces[trial],dtype=int).T
            axis.imshow(states,cmap=ListedColormap(["#e0e6ed","#218b72"]),vmin=0,vmax=1,
                        aspect="auto",interpolation="nearest",extent=[.5,states.shape[1]+.5,2.5,-.5])
            axis.set_xlim(.5,520.5)
            axis.set_yticks(range(3))
            axis.set_yticklabels(["On pot 1","On pot 2","Stove on"] if trial==0 else ["","",""])
            axis.set_title("k=%d, trial %d: %s (%d)"%(k,trial,"success" if episode["success"] else "failure",
                                                    episode["control_steps"]),fontsize=10)
            axis.set_xticks([100,300,500])
            if row_index==2:
                axis.set_xlabel("Executed control step")
            axis.axvline(states.shape[1],color="#536178",linewidth=.8)
    figure.suptitle("Task 08: goal truth after every action | green = true; gray = false; blank = episode ended",fontsize=13)
    for extension in ["png","svg"]:
        figure.savefig(str(output/("moka_goal_timelines."+extension)),dpi=170)
    plt.close(figure)
    print(json.dumps({"figures":8,"output":str(output)}))


if __name__=="__main__":
    main()

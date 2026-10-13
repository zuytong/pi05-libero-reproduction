"""Add visible terminal-state markers to a copy of the vector goal plot."""

import json
import pathlib
import xml.etree.ElementTree as ET


def main():
    root=pathlib.Path(__file__).resolve().parent
    source=root/"comparison_results/figures/moka_goal_timelines.svg"
    summary=json.loads((root/"comparison-summary.json").read_text(encoding="utf-8"))
    namespace="http://www.w3.org/2000/svg"
    ns={"s":namespace}
    ET.register_namespace("",namespace)
    tree=ET.parse(source)
    svg=tree.getroot()
    clips={element.attrib["id"]:element.find("s:rect",ns).attrib
           for element in svg.findall(".//s:clipPath",ns)}
    markers=0
    for row_index,condition in enumerate(summary["conditions"]):
        for trial in range(5):
            episode=condition["moka_episodes"][trial]
            assert episode["trial_id"]==trial
            axis_id="axes_%d"%(row_index*5+trial+1)
            axis=svg.find(".//s:g[@id='%s']"%axis_id,ns)
            image=axis.find("s:g[@clip-path]",ns)
            rectangle=clips[image.attrib["clip-path"][5:-1]]
            left,top,width,height=[float(rectangle[key]) for key in ("x","y","width","height")]
            x=left+(episode["control_steps"]-.5)/520*width
            group=ET.SubElement(axis,"{%s}g"%namespace,{"id":axis_id+"_terminal_goals"})
            for index,value in enumerate(episode["final_goals"]):
                y=top+(index+.5)/3*height
                ET.SubElement(group,"{%s}circle"%namespace,
                              {"cx":str(x),"cy":str(y),"r":"2.8",
                               "fill":"#218b72" if value else "#b7c4d3",
                               "stroke":"#ffffff","stroke-width":"0.7"})
                markers+=1
    assert markers==45
    output=root/"figures"
    output.mkdir(exist_ok=True)
    tree.write(output/"moka_goal_timelines_marked.svg",encoding="utf-8",xml_declaration=True)
    (root/"figure-annotation-verification.json").write_text(json.dumps(
        {"status":"passed","source":str(source),"terminal_markers":markers,
         "episodes":15,"data":"Final goal values from verified episode records"},indent=2),encoding="utf-8")
    print(json.dumps({"terminal_markers":markers,"output":str(output/"moka_goal_timelines_marked.svg")}))


if __name__=="__main__":
    main()

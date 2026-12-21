"""Assemble and verify the repaired 335- and 359-episode LeRobot datasets."""

from collections import Counter, defaultdict
import argparse
from math import dist
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import pyarrow.parquet as pq

from fill_eval_grid import cells_for, starts_from_dataset
from fill_joint_grid import joint_cell
from prepare_control_hotfix_collection import REPORT, ROOT, read, write


def main(prepare_retained=False):
    for key, relative in {"HF_HOME":"kit-local/cache/huggingface","HF_DATASETS_CACHE":"hf-ds",
                          "HF_LEROBOT_HOME":"datasets","TORCH_HOME":"kit-local/cache/torch"}.items():
        os.environ[key] = str(ROOT/relative)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from lerobot.datasets.dataset_tools import split_dataset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from assemble_joint_fill import check_act_training_batch, check_merged_release, merge_sources
    from assemble_grasp_recovery import record_training_indices

    variants = ROOT/"datasets/local"
    source=variants/"cup-stacking-v18-joint256-verified"
    destination=variants/"cup-stacking-v18-control10-335"
    far_destination=variants/"cup-stacking-v19-control10-far-blue-359"
    targets={row["old_episode"]:row for row in read(REPORT/"replacement-targets.json")["profiles"]}
    requirements=set(targets)
    kept=[i for i in range(335) if i not in requirements]
    assert len(kept)==169
    staging=REPORT/"staging"
    retained=staging/"retained-machine"
    retained_status=staging/"retained-status.json"
    if prepare_retained:
        staging.mkdir(exist_ok=True)
        if retained.exists():
            raise FileExistsError(retained)
        write(retained_status,dict(stage="running"))
        try:
            with TemporaryDirectory(prefix="retained-",dir=staging) as tmp:
                ds=LeRobotDataset(f"local/{source.name}",root=source,video_backend="pyav")
                result=split_dataset(ds,{"retained-machine":kept},output_dir=Path(tmp))["retained-machine"].root
                original=starts_from_dataset(source)
                assert starts_from_dataset(result)==[original[i] for i in kept]
                result.rename(retained)
        except Exception:
            write(retained_status,dict(stage="failed"))
            raise
        write(retained_status,dict(stage="verified"))
        return
    controls=read(REPORT/"campaign-progress.json")
    replacements={int(i):row for i,row in controls["replacements"].items()}
    assert set(replacements)==requirements and len(requirements)==190
    legacy=read(REPORT/"legacy-teacher-provenance.json")
    for idx,row in replacements.items():
        kind=legacy.get(str(idx),{}).get("kind")
        assert (row["recovery"],row["grasp_recovery"])==(kind=="placement_recovery",kind=="grasp_recovery")

    def open_dataset(path):
        return LeRobotDataset(f"local/{path.name}",root=path,video_backend="pyav")

    def select(source, indices, scratch, name):
        ds=open_dataset(source)
        if list(indices)==list(range(ds.num_episodes)):
            return source
        return split_dataset(ds,{name:indices},output_dir=scratch)[name].root

    def grouped(indices, scratch):
        by_source=defaultdict(list)
        for i in indices:
            by_source[Path(replacements[i]["dataset"])].append((replacements[i]["episode"],i))
        paths, order = [], []
        for j,(source, rows) in enumerate(by_source.items()):
            rows=sorted(rows)
            paths.append(select(source,[ep for ep,_ in rows],scratch,f"replacement-{j:03}"))
            order.extend(i for _,i in rows)
        return paths, order

    def data(path, *, episode=None):
        columns=["frame_index","action","observation.state","object_position.blue_cup",
            "object_position.pink_cup","lighting.rect_light"]
        filters=[("episode_index","=",episode)] if episode is not None else None
        return pq.read_table(path/"data",columns=[*columns,"index"],filters=filters).sort_by("index").select(columns)

    def verify(staged, original, order):
        ds=open_dataset(staged)
        assert (ds.num_episodes,ds.meta.fps)==(len(order),60)
        original_starts=starts_from_dataset(original)
        starts=starts_from_dataset(staged)
        joint_counts=Counter(joint_cell(start) for start in starts)
        assert sum(None not in cell for cell in joint_counts)==256
        by_axis=[cells_for(start) for start in starts]
        absolute={axis:len({x[axis] for x in by_axis if x[axis] is not None}) for axis in by_axis[0]}
        cup_pair_cells=len({(x["blue_cup"],x["pink_cup"]) for x in by_axis
                            if x["blue_cup"] is not None and x["pink_cup"] is not None})
        far_radii=[]
        for i,old in enumerate(order):
            assert cells_for(starts[i])==cells_for(original_starts[old])
            assert joint_cell(starts[i])==joint_cell(original_starts[old])
            expected=replacements.get(old)
            assert starts[i]==(expected["start"] if expected else original_starts[old])
            if expected:
                src,src_ep=Path(expected["dataset"]),expected["episode"]
                if old >= 335:
                    target=targets[old]
                    radius=dist(starts[i]["object_position"]["blue_cup"][:2],target["reset_tcp_xy_m"])
                    lo,hi=target["blue_tcp_range_m"]
                    assert lo <= radius < hi
                    far_radii.append(radius)
            else:
                src,src_ep=original,old
            assert data(src,episode=src_ep).to_pydict()==data(staged,episode=i).to_pydict(),(i,old)
            meta=ds.meta.episodes[i]
            for idx in (meta["dataset_from_index"],meta["dataset_to_index"]-1):
                sample=ds[int(idx)]
                for camera in ("front","wrist"):
                    assert sample[f"observation.images.{camera}"].shape==(3,480,640)
                    assert float(sample[f"observation.images.{camera}"].std())>.005
        table=pq.read_table(staged/"data").sort_by("index")
        check_merged_release(table,list(ds.meta.episodes))
        check_act_training_batch(staged,ds.meta.episodes[169]["dataset_from_index"],60)
        witnesses=[dict(episode=i,source=Path(replacements[old]["dataset"]).name,**replacements[old]["witness"])
                   for i,old in enumerate(order) if old in replacements and replacements[old].get("witness")]
        assert len(witnesses)==64
        record_training_indices(staged,0,witnesses)
        training_index=staged/"meta/grasp-training-indices.json"
        write(training_index,dict(read(training_index),dataset=staged.name))
        predecessor = ("cup-stacking-v18-joint256-verified" if len(order)==335
                       else "cup-stacking-v19-far-blue-359")
        far_description = ""
        if far_radii:
            assert len(far_radii)==24
            assert len({x["rect_light"] for x in by_axis[-24:]})==16
            far_description = ("此版在 335 筆修正版上追加 24 筆重錄的遠端藍杯示範。"
                               f"按實存首幀，藍杯距起始 TCP {100*min(far_radii):.2f}–"
                               f"{100*max(far_radii):.2f} cm，覆蓋全部 16 個光照格。\n\n")
        (staged/"README.md").write_text(
            "---\npretty_name: Cup Stacking Control 10\nlanguage:\n- zh\n"
            "tags:\n- robotics\n- imitation-learning\n- lerobot\n- isaac-sim\n---\n\n"
            f"# Cup Stacking · 控制設定修正版 · {len(order)} 筆\n\n"
            f"共 {len(order)} 筆、{ds.num_frames:,} 幀，採樣率 60 Hz。"
            "輸入為前方和手腕 RGB 與 9 維關節狀態，動作為 7 維絕對關節位置目標和 1 維夾爪命令。\n\n"
            "## 資料怎麼收\n\n"
            f"保留原資料中已使用阻尼 10 的 169 筆課程 state machine 示範，另有 {len(order)-169} 筆替換為新錄製。"
            "替換資料含原鍵盤來源的 16 個開局，以及原自訂老師的標準與修正動作。"
            "部分重試使用採集端的杯位回饋，補錄的時限最長為 1,560 步。"
            "新錄製逐場確認 PhysX 的九個關節阻尼均為 10，reset 後重繪 5 次。"
            "Parquet 的杯位和光照欄位可用於分析，標準 ACT 訓練使用圖像、關節狀態及示範動作。\n\n"
            f"{far_description}"
            "## 覆蓋與驗收\n\n"
            "用實存首幀計算相對位移（粉杯 XY 減藍杯 XY）與光強／色溫的 4×4×4×4 聯合覆蓋，"
            "結果為 **256/256 格**。"
            f"藍杯位置 {absolute['blue_cup']}/16、粉杯位置 {absolute['pink_cup']}/16、"
            f"光照 {absolute['rect_light']}/16、兩杯絕對位置配對 {cup_pair_cells}/256。\n\n"
            "逐筆驗證兩路相機首尾幀、完整疊杯幾何、開爪後至少 30 步穩定且手掌撤至藍杯上方至少 12 cm。"
            "64 筆抓取或放杯回正示範另保留偏移和回正事件。"
            "可用 `meta/grasp-detour-mask.npy` 排除刻意偏移前的訓練起點。\n\n"
            "## 與上一版的差異\n\n"
            f"[上一版資料集]({predecessor}) 的鍵盤和自訂老師資料使用當時的預設阻尼。"
            "此版替換那些回合，使新舊保留資料的阻尼設定對齊。"
            "兩版的 joint coverage 格數相同，重收回合的動作與畫面來自新的模擬執行。"
            "[課程控制與 seed 修正](https://github.com/HCIS-Lab/physical-ai26-course-project/commit/60e3e6ec4c347115e1da25fcbc75410c79f1bafd)\n\n"
            "## 讀取\n\n"
            "用有權限的 Hugging Face 帳號登入後，在課程的 LeRobot 環境讀取。\n\n"
            "```python\nfrom lerobot.datasets.lerobot_dataset import LeRobotDataset\n"
            f'dataset = LeRobotDataset("PAI202601/{staged.name}", video_backend="pyav")\n'
            "```\n",
            encoding="utf-8")
        return dict(episodes=len(order),frames=ds.num_frames,retained=len(kept),replaced=len(order)-len(kept),
                    joint_cells=256,absolute_cells=absolute,cup_pair_cells=cup_pair_cells,
                    far_blue_range_cm=[100*min(far_radii),100*max(far_radii)] if far_radii else None,
                    indices_old_by_new=order,strict_camera_validated=len(order))

    for target in (destination,far_destination):
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite an existing final dataset: {target}")
    with TemporaryDirectory(prefix="control10-assembly-",dir=variants) as name:
        scratch=Path(name)
        print("Copying the 169 unchanged state-machine episodes",flush=True)
        if retained_status.is_file() and read(retained_status)["stage"]=="running":
            print("Waiting for the retained-source preparation.",flush=True)
            for _ in range(180):
                if read(retained_status)["stage"]!="running":
                    break
                sleep(10)
            else:
                raise TimeoutError(f"Retained-source preparation did not finish: {retained_status}")
        machine=retained if retained.is_dir() else select(source,kept,scratch,"retained-machine")
        paths,order=grouped(sorted(i for i in requirements if i<335),scratch/"main")
        staged=scratch/destination.name
        merge_sources([machine,*paths],staged,link_videos=True)
        order=kept+order
        main_audit=verify(staged,source,order)
        print("Verifying the 24 re-recorded far-blue additions",flush=True)
        extras,far_order=grouped(sorted(i for i in requirements if i>=335),scratch/"far")
        staged_far=scratch/far_destination.name
        merge_sources([staged,*extras],staged_far,link_videos=True)
        far_order=order+far_order
        far_audit=verify(staged_far,variants/"cup-stacking-v19-far-blue-359",far_order)
        # Only publish locally after both datasets pass; keep the source datasets intact.
        staged.rename(destination)
        staged_far.rename(far_destination)
    main_audit["dataset"]=str(destination)
    far_audit["dataset"]=str(far_destination)
    write(REPORT/"assembly.json",dict(v18=main_audit,v19=far_audit))
    print("Both repaired LeRobot datasets verified.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-retained",action="store_true")
    main(parser.parse_args().prepare_retained)

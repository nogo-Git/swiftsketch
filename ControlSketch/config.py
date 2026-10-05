import argparse
import os
import random
import numpy as np
import torch



TARGET_DICT_EXTENSIONS = (".npy", ".npz")
TARGET_IMAGE_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".gif",
    ".webp",
    ".tif",
    ".tiff",
)
TARGET_FILE_EXTENSIONS = TARGET_IMAGE_EXTENSIONS + TARGET_DICT_EXTENSIONS


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(
        "expected a boolean value (true/false)"
    )



def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def build_parser():
    parser = argparse.ArgumentParser()

    # =================================
    # ============ general ============
    # =================================
    parser.add_argument("--target", help="target image or npy/npz dict path")
    parser.add_argument("--save_svg_in_dict", type=int, default=1, help="if 1 and target_is_dict is 1, save the final svg in the dict") 
    parser.add_argument("--output_dir", type=str, default="",
                        help="directory to save the output images")
    parser.add_argument("--use_cpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fix_scale", type=int, default=0, help="if the target image is not squared, it is recommended to fix the scale")
    parser.add_argument("--sort_final_sketch", type=int, default=1, help="sort the strokes in the final SVG file")

    # =================================
    # ============ wandb ============
    # =================================
    parser.add_argument("--use_wandb", type=int, default=0)
    parser.add_argument("--wandb_user", type=str, default="")
    parser.add_argument("--wandb_name", type=str, default="defualt")
    parser.add_argument("--wandb_project_name", type=str, default="")
    parser.add_argument("--experiment_name", type=str, default="")
   
    # =================================
    # =========== training ============
    # =================================
    parser.add_argument("--num_iter", type=int, default=2000,
                        help="number of optimization iterations")
    parser.add_argument("--lr_scheduler", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.8)
    parser.add_argument("--batch_size", type=int, default=1,
                        help="for optimization it's only one image")
    parser.add_argument("--save_interval", type=int, default=100)
    parser.add_argument("--object_size_ratio", type=float, default=0.75)     
    parser.add_argument("--render_size", type=int, default=512)   
    parser.add_argument("--output_svg_size", type=int, default=512) 
    

    # =================================
    # ======== strokes params =========
    # =================================
    parser.add_argument("--num_strokes", type=int,
                        default=32, help="number of strokes used to generate the sketch, this defines the level of abstraction")
    parser.add_argument("--width", type=float,
                        default=2.5, help="stroke width")
    parser.add_argument("--control_points_per_seg", type=int, default=4)
    parser.add_argument("--num_segments", type=int, default=1,
                        help="number of segments for each stroke, each stroke is a bezier curve with 4 control points")
   
    # ====================================================
    #== attention map for strokes initialization params ==
    # ====================================================
    parser.add_argument("--use_init_method", type=int, default=1,
                        help="if True, use the initialization method to set the location of the initial strokes, and not random")
    parser.add_argument("--object_name", type=str, default="", help="the word for extrcting the object attention map")
    parser.add_argument("--attn_model", type=str,  default="diffusion", choices=["diffusion", "clip"], help="Choose between 'diffusion' and 'clip'")
    parser.add_argument("--init_placement", type=str, default="kmeans",
                        choices=["kmeans", "semantic"],
                        help="initial stroke placement method")
    parser.add_argument("--semantic_parts", type=str, default="outline",
                        help="comma-separated semantic parts for initialization, e.g. outline,eyes,nose")
    parser.add_argument("--semantic_weights", type=str,
                        default="outline=1.0,eyes=3.0,nose=2.0,ears=1.5,stripes=0.5,pattern=0.5",
                        help="comma-separated semantic weights, e.g. outline=1.0,eyes=3.0")
    parser.add_argument("--semantic_vlm_model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument(
        "--max_parts", "--semantic_vlm_max_parts",
        dest="max_parts", type=int, default=8,
    )
    parser.add_argument("--vlm_seed", type=int, default=0)
    parser.add_argument("--vlm_temperature", type=float, default=0.3)
    parser.add_argument(
        "--use_caption", type=parse_bool, nargs="?", const=True, default=False,
        help="include the input caption in the semantic-part VLM prompt",
    )
    parser.add_argument(
        "--element_candidates", choices=["none", "commonsketch"],
        default="none",
    )
    parser.add_argument(
        "--candidate_filter", choices=["visible", "all"], default="visible",
    )
    parser.add_argument(
        "--element_source", choices=["vlm_filtered", "all", "commonsense"],
        default="vlm_filtered",
        help="which elements reach the segmenter. vlm_filtered is the current "
             "behaviour: only what the VLM listed. commonsense sends the whole "
             "included class table. all sends that plus any image-specific part "
             "the VLM named. The VLM never removes an element outside "
             "vlm_filtered; presence is decided by SAM3.",
    )
    parser.add_argument(
        "--weight_source", choices=["vlm", "table"], default="vlm",
        help="where element weights come from. vlm is the current per-image "
             "enumeration; table is the reviewed class weight table, which is "
             "the same for every image of a class.",
    )
    parser.add_argument(
        "--element_weight_root", type=str, default="",
        help="directory of class weight tables; defaults to configs/element_weights",
    )
    parser.add_argument(
        "--noun_phrase_rules", type=str, default="",
        help="rules mapping element ids to segmenter noun phrases; defaults to "
             "configs/noun_phrase_rules.json",
    )
    parser.add_argument(
        "--sam3_record_threshold", type=float, default=None,
        help="keep SAM3 detections down to this score so an absent element "
             "still carries a number. Defaults to the confidence threshold, "
             "which reproduces the historical output.",
    )
    parser.add_argument("--sam3_max_record_masks", type=int, default=8)
    parser.add_argument(
        "--union_area_check", type=parse_bool, nargs="?", const=True,
        default=True,
        help="apply --semantic_max_part_area_ratio to the union of an "
             "element's masks as well as to each one. Off reproduces the "
             "earlier behaviour, where several accepted masks could union "
             "into the whole object.",
    )
    parser.add_argument(
        "--geo_reference", choices=("auto", "elements"), default="auto",
        help="auto: the semantic elements under --init_placement semantic, "
             "the foreground outline otherwise. elements: build the reference "
             "from the semantic elements even under --init_placement kmeans, "
             "which still places the strokes.",
    )
    parser.add_argument(
        "--duplicate_mask_iou", type=float, default=0.9,
        help="for the table element sources, drop the lower-scoring element "
             "of any pair whose masks in the same image reach this IoU. The "
             "kept element takes the largest weight of the group, then all "
             "weights are renormalised. 0 disables.",
    )
    parser.add_argument(
        "--commonsketch_elements_path", default=os.path.expanduser(
            "~/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json"
        ),
    )
    parser.add_argument(
        "--reference_visibility_root", default=os.path.expanduser(
            "~/sketch/eval/outputs_eval_20260825"
        ),
    )
    parser.add_argument(
        "--rebuild_reference", type=parse_bool, nargs="?",
        const=True, default=False,
    )
    parser.add_argument("--cache_dir", type=str, default="")
    parser.add_argument(
        "--rebuild_geo_reference", type=parse_bool, nargs="?",
        const=True, default=False,
        help="rebuild only geometry fields, retaining cached VLM/SAM results",
    )
    parser.add_argument("--semantic_vlm_weight_min", type=float, default=0.5)
    parser.add_argument("--semantic_vlm_weight_max", type=float, default=4.0)
    parser.add_argument("--semantic_fallback", type=str, default="kmeans",
                        choices=["kmeans", "error"],
                        help="fallback behavior if semantic initialization fails")
    parser.add_argument(
        "--outline_budget_ratio", type=float, default=0.5,
        help="beta: share of the stroke budget reserved for the object outline. "
             "Applies to --semantic_parts auto, where the default 0.5 reproduces "
             "the historical split exactly. With a manual --semantic_parts list "
             "the split keeps following --semantic_weights instead.",
    )
    parser.add_argument(
        "--instance_floor", choices=["per_instance", "per_element", "none"],
        default="per_element",
        help="lower bound each element gets before the remainder is shared. "
             "per_element is the historical behaviour and the default. none "
             "removes the floor entirely, so low-weight elements reach zero "
             "strokes and the weights select what gets drawn. per_instance "
             "reserves one stroke per segmented instance and sheds the "
             "lowest-weight elements when those floors overrun the budget.",
    )
    parser.add_argument(
        "--weight_threshold", type=float, default=0.05,
        help="normalised weight an element needs before it is granted a floor. "
             "Only --instance_floor per_element uses it; none hands out no "
             "floors and per_instance takes its floors from the instance "
             "counts. The remainder is always shared over every element.",
    )
    parser.add_argument(
        "--instance_placement", choices=["proportional", "top_k"],
        default="proportional",
        help="how one element's strokes spread over the contours of its mask. "
             "proportional follows contour length and is the historical "
             "behaviour. top_k puts one stroke on each of the largest contours "
             "and leaves the smallest uncovered when strokes run out.",
    )
    parser.add_argument("--semantic_min_perimeter", type=float, default=8.0,
                        help="minimum contour perimeter used for semantic initialization")
    parser.add_argument("--semantic_outline_overlap_tolerance", type=float, default=4.0,
                        help="distance in pixels used to remove part-contour segments overlapping the object outline; 0 disables removal")
    parser.add_argument("--semantic_segmenter", type=str, default="sam3",
                    choices=["none", "grounded_sam", "sam3"])
    parser.add_argument("--grounding_dino_model", type=str,
                        default="IDEA-Research/grounding-dino-base")
    parser.add_argument("--sam_model", type=str,
                        default="facebook/sam-vit-base")
    parser.add_argument("--grounding_box_threshold", type=float, default=0.25)
    parser.add_argument("--grounding_text_threshold", type=float, default=0.20)
    parser.add_argument("--semantic_min_area_ratio", type=float, default=0.0002)
    parser.add_argument("--semantic_max_masks_per_part", type=int, default=4)
    parser.add_argument("--grounding_max_box_object_area_ratio", type=float, default=0.90)
    parser.add_argument("--semantic_max_part_area_ratio", type=float, default=0.90)
    parser.add_argument("--grounding_prefer_small_boxes", type=int, default=1)
    parser.add_argument("--semantic_curvature_sampling", type=int, default=0,
                        help="if 1, sample contour points with curvature-aware density")
    parser.add_argument("--semantic_curvature_weight", type=float, default=2.0,
                        help="higher values place more points near high-curvature contour regions")
    parser.add_argument("--semantic_curvature_window", type=int, default=6,
                        help="neighbor window used for discrete curvature estimation")
    parser.add_argument("--semantic_min_sampling_density", type=float, default=0.20,
                        help="minimum sampling density kept on straight contour regions")
    parser.add_argument("--semantic_sdt_loss_weight", type=float, default=0.0)
    parser.add_argument("--semantic_sdt_loss_margin", type=float, default=2.0)
    parser.add_argument("--semantic_sdt_outside_margin", type=float, default=2.0)
    parser.add_argument("--semantic_sdt_inside_margin", type=float, default=4.0)
    parser.add_argument("--semantic_sdt_inside_weight", type=float, default=0.5)
    parser.add_argument("--semantic_sdt_samples_per_segment", type=int, default=8)
    parser.add_argument("--semantic_sdt_loss_ramp_iters", type=int, default=0)
    parser.add_argument("--semantic_dir_loss_weight", type=float, default=0.0)
    parser.add_argument("--semantic_dir_samples_per_segment", type=int, default=8)
    parser.add_argument("--semantic_dir_gradient_min_norm", type=float, default=1e-3)
    parser.add_argument("--semantic_dir_loss_ramp_iters", type=int, default=0)
    parser.add_argument("--geo_pos_weight", type=float, default=1.0)
    parser.add_argument("--geo_cov_weight", type=float, default=1.0)
    parser.add_argument("--geo_tan_weight", type=float, default=0.0)
    parser.add_argument("--geo_anchor_weight", type=float, default=10.0)
    parser.add_argument("--geo_tau0", type=float, default=16.0,
                        help="initial pseudo-Huber scale in pixels at width 224")
    parser.add_argument("--geo_tau1", type=float, default=2.0,
                        help="final pseudo-Huber scale in pixels at width 224")
    parser.add_argument("--geo_hold", type=float, default=0.5)
    parser.add_argument("--geo_decay", type=float, default=0.2)
    parser.add_argument(
        "--grad_log", type=parse_bool, nargs="?", const=True, default=True,
        help="record per-step SDS/geometry gradient diagnostics",
    )
    parser.add_argument(
        "--grad_log_every", type=int, default=1,
        help="interval for rows written to grad_log.csv",
    )
    parser.add_argument("--geo_polyline_segments", type=int, default=16)
    parser.add_argument("--geo_cov_subsample", type=int, default=4096)
    parser.add_argument("--geo_chunk", type=int, default=4096)
    parser.add_argument("--geo_min_component_len", type=int, default=15,
                        help="minimum edge length at width 224")
    parser.add_argument("--geo_blur", type=float, default=1.0)
    parser.add_argument("--geo_structure_rho", type=float, default=2.0)
    parser.add_argument("--sam3_python", type=str, default="",
                            help="path to python executable in sam3 conda env")
    parser.add_argument("--sam3_checkpoint_path", type=str, default="",
                            help="optional local SAM 3 checkpoint path")
    parser.add_argument("--sam3_confidence_threshold", type=float, default=0.5) 
    parser.add_argument("--annotate_clip_score", type=int, default=0,
                    help="if 1, write the CLIP score on final_sketch.png")
    parser.add_argument("--clip_score_model", type=str, default="ViT-B/32",
                        help="CLIP model used by compute_clip_score")
    parser.add_argument("--clip_score_device", type=str, default="auto",
                        choices=["auto", "cpu", "cuda"],
                        help="device used by compute_clip_score")
    parser.add_argument("--clip_score_jit", type=int, default=0,
                        help="if 1, load the CLIP score model with jit=True")

    # =================================
    # ============= control_net sds loss ==============
    # =================================
    parser.add_argument("--diffusion_model", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--diffusion_timesteps", type=int, default=1000)
    parser.add_argument("--diffusion_guidance_scale", type=int, default=100)
    parser.add_argument("--caption", type=str, default="")
    parser.add_argument("--conditioning_scale", type=float, default=0.15)
    parser.add_argument("--sds_loss_weight", type=float, default=1.0,
                        help="0 skips SDS: the diffusion model and ControlNet are never loaded")
    parser.add_argument("--condition", type=str, default="depth", choices=["depth", "hed", "scribble", "seg", "canny", "normal"], 
                        help="Choose between depth, hed, scribble, seg, canny, normal")
   

    return parser


def parse_arguments():
    import pydiffvg
    import wandb

    parser = build_parser()
    args = parser.parse_args()
    if args.grad_log_every < 1:
        parser.error("--grad_log_every must be at least 1")

    set_seed(args.seed)

    assert os.path.isfile(args.target), f"{args.target} does not exists!"

    args.target_is_dict= os.path.splitext(os.path.basename(args.target))[-1] == ".npy" or os.path.splitext(os.path.basename(args.target))[-1] == ".npz"

    if args.output_dir=="":
        abs_path = os.path.abspath(os.getcwd())
        args.output_dir = f"{abs_path}/output_sketches/"

    test_name = os.path.splitext(os.path.basename(args.target))[0]
    output_dir = f"{args.output_dir}/{test_name}/"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    args.output_dir_target=output_dir
    if not args.cache_dir:
        args.cache_dir = os.path.join(output_dir, "cache")
    args.semantic_vlm_max_parts = args.max_parts

    if args.wandb_name=="defualt":
        args.wandb_name = f"{test_name}_{args.num_strokes}_strokes"

    args.output_dir = os.path.join(output_dir, args.wandb_name)
    if not os.path.exists(args.output_dir):
        os.mkdir(args.output_dir)

    jpg_logs_dir = f"{args.output_dir}/jpg_logs"
    svg_logs_dir = f"{args.output_dir}/svg_logs"
    if not os.path.exists(jpg_logs_dir):
        os.mkdir(jpg_logs_dir)
    if not os.path.exists(svg_logs_dir):
        os.mkdir(svg_logs_dir)

    if args.use_wandb:
       wandb.init(project=args.wandb_project_name, entity=args.wandb_user,
                   config=args, name=args.wandb_name, id=wandb.util.generate_id())
       
    use_gpu = not args.use_cpu
    if not torch.cuda.is_available():
        use_gpu = False
        print("CUDA is not configured with GPU, running with CPU instead.")
    if use_gpu:
        args.device = torch.device("cuda" if (
            torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu")
    else:
        args.device = torch.device("cpu")

    pydiffvg.set_use_gpu(torch.cuda.is_available() and use_gpu)
    pydiffvg.set_device(args.device)
    return args


if __name__ == "__main__":
    args = parse_arguments()
    final_config = vars(args)
    np.save(f"{args.output_dir}/config_init.npy", final_config)

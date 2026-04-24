"""
run.py
------
Command-Line Interface for the AI Referee System.

Usage:
    python run.py --input match.mp4 --output outputs/result.mp4
    python run.py --input match.mp4 --output result.mp4 --model models/best.pt
    python run.py --input match.mp4 --max_frames 300   # Quick test: only 300 frames
    python run.py --info match.mp4                      # Just show video info
"""

import argparse
import sys
import os


def main():
    parser = argparse.ArgumentParser(
        description="AI Referee Decision System - Football Video Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a full match (uses config/settings.yaml) 
  python run.py --input match.mp4 --output outputs/result.mp4

  # Quick test on first 300 frames
  python run.py --input match.mp4 --output test_out.mp4 --max_frames 300

  # Use a custom config
  python run.py --input match.mp4 --config my_config.yaml

  # Just show video metadata
  python run.py --info match.mp4

  # Launch the Streamlit web app
  streamlit run app.py
        """
    )

    parser.add_argument("--input", type=str, help="Path to input video file")
    parser.add_argument("--output", type=str, default="outputs/videos/result.mp4",
                        help="Path to save annotated output video")
    parser.add_argument("--config", type=str, default="config/settings.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--model", type=str,
                        help="Override model weights path (e.g., yolov8n.pt)")
    parser.add_argument("--max_frames", type=int, default=None,
                        help="Only process this many frames (for quick testing)")
    parser.add_argument("--conf", type=float, default=None,
                        help="Override confidence threshold (0.0-1.0)")
    parser.add_argument("--info", type=str, metavar="VIDEO",
                        help="Show video info and exit")
    parser.add_argument("--no_trails", action="store_true",
                        help="Disable ball trajectory trails")
    parser.add_argument("--no_field_lines", action="store_true",
                        help="Disable field boundary overlay")

    args = parser.parse_args()

    # ── Info mode: just print video metadata ─────────────────────────────
    if args.info:
        from src.pipeline import FootballPipeline
        info = FootballPipeline.get_video_info(args.info)
        print("\n📹 Video Information:")
        print(f"  Resolution: {info.get('width')}x{info.get('height')}")
        print(f"  FPS:        {info.get('fps', 0):.2f}")
        print(f"  Frames:     {info.get('total_frames', 0):,}")
        dur = info.get('duration_secs', 0)
        print(f"  Duration:   {int(dur//60)}m {int(dur%60)}s")
        print(f"\n💡 Tip: Set field boundaries in config/settings.yaml based on these dimensions")
        return

    # ── Validate required args ────────────────────────────────────────────
    if not args.input:
        parser.print_help()
        print("\n❌ Error: --input is required")
        sys.exit(1)

    if not os.path.exists(args.input):
        print(f"❌ Error: Input file not found: {args.input}")
        sys.exit(1)

    if not os.path.exists(args.config):
        print(f"❌ Error: Config file not found: {args.config}")
        print("   Create it by copying config/settings.yaml and editing the paths")
        sys.exit(1)

    # ── Apply CLI overrides to config ─────────────────────────────────────
    import yaml
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.model:
        cfg["model"]["weights"] = args.model
        print(f"[CLI] Model override: {args.model}")

    if args.conf is not None:
        cfg["model"]["confidence_threshold"] = args.conf
        print(f"[CLI] Confidence override: {args.conf}")

    if args.no_trails:
        cfg["output"]["draw_tracks"] = False

    if args.no_field_lines:
        cfg["output"]["draw_field_lines"] = False

    # Write modified config to temp file
    tmp_cfg = "config/_cli_run.yaml"
    with open(tmp_cfg, "w") as f:
        yaml.dump(cfg, f)

    # ── Run pipeline ──────────────────────────────────────────────────────
    from src.pipeline import FootballPipeline

    print(f"\n⚽ AI Referee Decision System")
    print(f"{'='*50}")
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print(f"Config: {args.config}")
    if args.max_frames:
        print(f"Max frames: {args.max_frames}")
    print(f"{'='*50}\n")

    try:
        pipeline = FootballPipeline(tmp_cfg)

        def progress_cb(done, total, fps):
            bar_len = 40
            filled = int(bar_len * done / total) if total > 0 else 0
            bar = "█" * filled + "░" * (bar_len - filled)
            pct = done / total * 100 if total > 0 else 0
            print(f"\r[{bar}] {pct:5.1f}% | {done}/{total} frames | {fps:.1f} fps",
                  end="", flush=True)

        result = pipeline.process_video(
            input_path=args.input,
            output_path=args.output,
            progress_callback=progress_cb,
            max_frames=args.max_frames
        )

        print(f"\n\n{'='*50}")
        print(f"✅ Processing complete!")
        print(f"{'='*50}")
        print(f"Output saved:     {result['output_path']}")
        print(f"Frames processed: {result['total_frames']:,}")
        print(f"Processing time:  {result['processing_time_secs']}s")
        print(f"Average speed:    {result['avg_fps']} fps")

        summary = result["summary"]
        print(f"\n📊 Decision Summary:")
        print(f"  Total events: {summary['total_decisions']}")
        print(f"  Goals:        {summary['goals']}")
        print(f"  Out events:   {summary['out_events']}")

        if summary["decision_log"]:
            print(f"\n🚨 Events:")
            for event in summary["decision_log"]:
                print(f"  Frame {event['frame']:5d}: {event['message']} "
                      f"(conf={event['confidence']:.2f})")

    except KeyboardInterrupt:
        print("\n\n⏹ Processing stopped by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

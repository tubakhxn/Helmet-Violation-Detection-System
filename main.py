# Entry point for real-time helmet detection system
# Usage: python main.py --source 0 or --source <video_path>

import argparse
from helmet_detector import HelmetViolationDetector
from utils import setup_output_dirs

def parse_args():
    parser = argparse.ArgumentParser(description="Helmet Violation Detection System")
    parser.add_argument('--source', type=str, default='0', help='Webcam index or video file path')
    return parser.parse_args()

def main():
    args = parse_args()
    setup_output_dirs()
    detector = HelmetViolationDetector(args.source)
    detector.run()

if __name__ == "__main__":
    main()

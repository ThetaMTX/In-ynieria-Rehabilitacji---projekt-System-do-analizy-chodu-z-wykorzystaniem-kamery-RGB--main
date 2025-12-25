"""
Standalone gait tracker using MediaPipe pose that annotates hip, knee, and ankle
angles against reference gait ranges derived from `Untitled spreadsheet - Sheet1.csv`.

Run directly:
    python gait_tracker.py

Press `q` to exit the OpenCV preview window.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

JointKey = Literal["hip", "knee", "ankle"]
SideKey = Literal["LEFT", "RIGHT"]

ASCII_PL_MAP = str.maketrans(
    "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ",
    "acelnoszzACELNOSZZ",
)

RANGE_TOLERANCE_DEG = 15.0
VISIBILITY_THRESHOLD = 0.5
DEFAULT_SMOOTH_ALPHA = 0.2


def ascii_pl(text: str) -> str:
    return text.translate(ASCII_PL_MAP)


JOINT_LABELS: Dict[JointKey, str] = {
    "hip": "Biodro",
    "knee": "Kolano",
    "ankle": "Kostka",
}

# Explicit MediaPipe landmark indices (based on the numbering diagram).
LANDMARK_IDS: Dict[SideKey, Dict[str, int]] = {
    "LEFT": {
        "hip": 23,
        "knee": 25,
        "ankle": 27,
        "heel": 29,
        "foot": 31,
    },
    "RIGHT": {
        "hip": 24,
        "knee": 26,
        "ankle": 28,
        "heel": 30,
        "foot": 32,
    },
}

GAIT_PHASE_RANGES: Dict[JointKey, Dict[str, Dict[str, Tuple[float, float] | str]]] = {
    "hip": {
        "initial_contact": {
            "label": "Initial Contact (kontakt pięty)",
            "range": (25.0, 35.0),
            "hint": "ok. 30° zgięcia przy kontakcie pięty",
        },
        "mid_stance": {
            "label": "Mid-stance (podpora środkowa)",
            "range": (0.0, 5.0),
            "hint": "powinno przechodzić przez pozycję neutralną",
        },
        "terminal_stance": {
            "label": "Terminal stance (podpora końcowa)",
            "range": (-5.0, 5.0),
            "hint": "utrzymaj neutral lub lekką ekstensję",
        },
        "terminal_swing": {
            "label": "Terminal swing",
            "range": (25.0, 35.0),
            "hint": "powrót do ok. 30° zgięcia",
        },
    },
    "knee": {
        "initial_contact": {
            "label": "Initial Contact (kontakt pięty)",
            "range": (0.0, 10.0),
            "hint": "kolano prawie wyprostowane",
        },
        "loading_response": {
            "label": "Loading response (pochłanianie obciążenia)",
            "range": (5.0, 25.0),
            "hint": "zgięcie amortyzujące 10–15°",
        },
        "mid_stance": {
            "label": "Mid-stance (podpora środkowa)",
            "range": (0.0, 15.0),
            "hint": "wraca do wyprostu",
        },
        "swing": {
            "label": "Swing",
            "range": (50.0, 75.0),
            "hint": "maks. zgięcie ok. 60°",
        },
        "terminal_swing": {
            "label": "Terminal swing",
            "range": (0.0, 10.0),
            "hint": "przygotowanie do wyprostu",
        },
    },
    "ankle": {
        "initial_contact": {
            "label": "Initial Contact (kontakt pięty)",
            "range": (90.0, 95.0),
            "hint": "ustawienie bliskie neutralnemu",
        },
        "mid_stance": {
            "label": "Mid-stance (podpora środkowa)",
            "range": (94.0, 96.0),
            "hint": "ok. 94° ",
        },
        "pre_swing": {
            "label": "Pre-swing",
            "range": (108.0, 112.0),
            "hint": "ok. 110° ",
        },
        "swing": {
            "label": "Swing",
            "range": (90.0, 95.0),
            "hint": "powrót do neutralnej pozycji",
        },
    },
}


def calculate_angle(a, b, c) -> float:
    """Returns the interior angle (degrees) at `b`."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return angle


def calculate_angle_3d(a, b, c) -> float:
    """Returns the interior angle (degrees) at `b` for 3D points."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom == 0:
        return 0.0
    cos_angle = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_angle))
    return angle


def flexion_from_points(a, b, c) -> float:
    """Approximate joint flexion (degrees) from three ordered points."""
    return float(max(0.0, 180.0 - calculate_angle(a, b, c)))


def flexion_from_points_3d(a, b, c) -> float:
    """Approximate joint flexion (degrees) from three ordered 3D points."""
    return float(max(0.0, 180.0 - calculate_angle_3d(a, b, c)))


def point_from_landmark(landmarks, landmark_enum):
    landmark = landmarks[landmark_enum.value]
    return [landmark.x, landmark.y]


def compute_lower_body_flexion(landmarks, side: SideKey):
    ids = LANDMARK_IDS[side]
    shoulder_lm = landmarks[getattr(mp_pose.PoseLandmark, f"{side}_SHOULDER").value]
    hip_lm = landmarks[ids["hip"]]
    knee_lm = landmarks[ids["knee"]]
    ankle_lm = landmarks[ids["ankle"]]
    foot_lm = landmarks[ids["foot"]]

    shoulder = [shoulder_lm.x, shoulder_lm.y, shoulder_lm.z]
    hip = [hip_lm.x, hip_lm.y, hip_lm.z]
    knee = [knee_lm.x, knee_lm.y, knee_lm.z]
    ankle = [ankle_lm.x, ankle_lm.y, ankle_lm.z]
    foot = [foot_lm.x, foot_lm.y, foot_lm.z]

    return (
        {
            "hip": flexion_from_points_3d(shoulder, hip, knee),
            "knee": flexion_from_points_3d(hip, knee, ankle),
            "ankle": flexion_from_points_3d(knee, ankle, foot),
        },
        {
            "hip": [hip_lm.x, hip_lm.y],
            "knee": [knee_lm.x, knee_lm.y],
            "ankle": [ankle_lm.x, ankle_lm.y],
        },
    )


@dataclass
class JointFeedback:
    ok: bool
    color: Tuple[int, int, int]
    label: str
    phase_label: str
    hint: str
    range_values: Tuple[float, float]


def evaluate_joint_range(joint_key: JointKey, flexion_value: float, phase: str, tolerance_deg: float) -> JointFeedback:
    phase_info = GAIT_PHASE_RANGES[joint_key][phase]
    low, high = phase_info["range"]
    low -= tolerance_deg
    high += tolerance_deg
    in_range = low <= flexion_value <= high
    return JointFeedback(
        ok=in_range,
        color=(0, 255, 0) if in_range else (0, 0, 255),
        label=JOINT_LABELS[joint_key],
        phase_label=phase_info["label"],  # type: ignore[arg-type]
        hint=phase_info["hint"],  # type: ignore[arg-type]
        range_values=phase_info["range"],  # type: ignore[arg-type]
    )


def draw_feedback_panel(
    image,
    feedback: Dict[JointKey, JointFeedback],
    assessment_info: Optional[Dict] = None,
):
    panel_height = 160
    if assessment_info:
        panel_height = 200  # More space for assessment info
    
    cv2.rectangle(image, (0, 0), (460, panel_height), (245, 117, 16), -1)
    cv2.putText(
        image,
        ascii_pl("Analiza chodu"),
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    y_offset = 48
    
    # Show assessment progress/stats
    if assessment_info:
        if assessment_info.get("collecting"):
            elapsed = assessment_info["elapsed"]
            duration = assessment_info["duration"]
            samples = assessment_info["samples"]
            progress = min(100, int((elapsed / duration) * 100))
            status_text = ascii_pl(f"Zbieranie danych: {elapsed:.1f}s / {duration:.1f}s ({progress}%) - {samples} probek")
            cv2.putText(
                image,
                status_text,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
            y_offset += 24
            
            # Show running averages
            if assessment_info.get("avg_values"):
                avg_text = ascii_pl(f"Srednia: B={assessment_info['avg_values']['hip']:.1f}° K={assessment_info['avg_values']['knee']:.1f}° K={assessment_info['avg_values']['ankle']:.1f}°")
                cv2.putText(
                    image,
                    avg_text,
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                y_offset += 20
        elif assessment_info.get("complete"):
            result_text = ascii_pl("OCENA ZAKONCZONA - Sprawdz konsolę")
            cv2.putText(
                image,
                result_text,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            y_offset += 24
            if assessment_info.get("all_ok"):
                result = ascii_pl("WYNIK: Chod POPRAWNY")
                color = (0, 255, 0)
            else:
                result = ascii_pl("WYNIK: Chod wymaga korekty")
                color = (0, 0, 255)
            cv2.putText(
                image,
                result,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )
            y_offset += 24

    issues = []
    for fb in feedback.values():
        if fb.ok:
            continue
        raw_text = f"{fb.label}: cel {fb.range_values[0]:.0f}-{fb.range_values[1]:.0f} stopni ({fb.hint})"
        issues.append(ascii_pl(raw_text))

    if issues:
        for row, text in enumerate(issues):
            cv2.putText(
                image,
                text,
                (10, y_offset + row * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
    else:
        if not assessment_info or not assessment_info.get("collecting"):
            cv2.putText(
                image,
                ascii_pl("Wszystko w normie"),
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 128, 0),
                2,
                cv2.LINE_AA,
            )


def main():
    parser = argparse.ArgumentParser(
        description=ascii_pl("Analizator zakresów kątowych chodu w czasie rzeczywistym (MediaPipe).")
    )
    parser.add_argument(
        "--side",
        default="LEFT",
        choices=["LEFT", "RIGHT"],
        help=ascii_pl("Którą stronę ciała monitorować."),
    )
    parser.add_argument(
        "--hip-phase",
        default="initial_contact",
        choices=list(GAIT_PHASE_RANGES["hip"].keys()),
        help=ascii_pl("Aktywna faza chodu dla biodra."),
    )
    parser.add_argument(
        "--knee-phase",
        default="loading_response",
        choices=list(GAIT_PHASE_RANGES["knee"].keys()),
        help=ascii_pl("Aktywna faza chodu dla kolana."),
    )
    parser.add_argument(
        "--ankle-phase",
        default="mid_stance",
        choices=list(GAIT_PHASE_RANGES["ankle"].keys()),
        help=ascii_pl("Aktywna faza chodu dla kostki."),
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help=ascii_pl("Indeks kamery (domyślnie 0). Ignorowane gdy używasz --video."),
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help=ascii_pl("Ścieżka do pliku wideo zamiast kamery."),
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default=None,
        help=ascii_pl("Wymuszona rozdzielczość WxH (np. 1280x720)."),
    )
    parser.add_argument(
        "--tolerance-hip",
        type=float,
        default=RANGE_TOLERANCE_DEG,
        help=ascii_pl("Tolerancja kątowa (°) dla biodra."),
    )
    parser.add_argument(
        "--tolerance-knee",
        type=float,
        default=25.0,
        help=ascii_pl("Tolerancja kątowa (°) dla kolana (domyślnie szersza)."),
    )
    parser.add_argument(
        "--tolerance-ankle",
        type=float,
        default=40.0,
        help=ascii_pl("Tolerancja kątowa (°) dla kostki (domyślnie szersza)."),
    )
    parser.add_argument(
        "--smooth-alpha",
        type=float,
        default=DEFAULT_SMOOTH_ALPHA,
        help=ascii_pl("Wygładzanie EMA (0 = wyłącz)."),
    )
    parser.add_argument(
        "--log",
        type=str,
        default=None,
        help=ascii_pl("Ścieżka do pliku CSV do zapisu kątów."),
    )
    parser.add_argument(
        "--assessment-duration",
        type=float,
        default=0.0,
        help=ascii_pl("Czas zbierania danych do oceny (sekundy, 0 = tryb ciągły). Domyślnie 0."),
    )
    args = parser.parse_args()

    active_phases = {"hip": args.hip_phase, "knee": args.knee_phase, "ankle": args.ankle_phase}
    tolerances = {"hip": args.tolerance_hip, "knee": args.tolerance_knee, "ankle": args.tolerance_ankle}

    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cap = cv2.VideoCapture(args.camera_index)

    if args.resolution and "x" in args.resolution:
        try:
            width_str, height_str = args.resolution.lower().split("x")
            width, height = int(width_str), int(height_str)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        except ValueError:
            print("Niepoprawny format --resolution, użyj np. 1280x720")

    if not cap.isOpened():
        raise RuntimeError(ascii_pl("Nie udało się otworzyć źródła wideo."))

    log_writer: Optional[csv.writer] = None
    log_file = None
    if args.log:
        log_file = open(args.log, "w", newline="", encoding="utf-8")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["timestamp", "hip", "knee", "ankle"])

    last_smoothed: Optional[Dict[JointKey, float]] = None

    # Assessment mode: collect data over time and evaluate at the end
    assessment_mode = args.assessment_duration > 0.0
    assessment_start_time: Optional[float] = None
    assessment_samples: Dict[JointKey, list[float]] = {"hip": [], "knee": [], "ankle": []}
    assessment_complete = False

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            flexion_values: Dict[JointKey, float] = {}
            anchors = {}
            joint_feedback: Dict[JointKey, JointFeedback] = {}

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                vis = {
                    "hip": landmarks[LANDMARK_IDS[args.side]["hip"]].visibility,
                    "knee": landmarks[LANDMARK_IDS[args.side]["knee"]].visibility,
                    "ankle": landmarks[LANDMARK_IDS[args.side]["ankle"]].visibility,
                }
                missing = [JOINT_LABELS[j] for j, v in vis.items() if v < VISIBILITY_THRESHOLD]
                if missing:
                    warn = ascii_pl("Słaba widoczność: " + ", ".join(missing))
                    cv2.putText(
                        image,
                        warn,
                        (10, 48),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    mp_drawing.draw_landmarks(
                        image,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                        mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
                    )
                    cv2.imshow(ascii_pl("Analiza chodu"), image)
                    if cv2.waitKey(10) & 0xFF == ord("q"):
                        break
                    continue

                flexion_values, anchors = compute_lower_body_flexion(landmarks, args.side)
                if args.smooth_alpha > 0:
                    if last_smoothed is None:
                        last_smoothed = flexion_values.copy()
                    else:
                        for joint in flexion_values:
                            last_smoothed[joint] = (
                                args.smooth_alpha * flexion_values[joint]
                                + (1.0 - args.smooth_alpha) * last_smoothed[joint]
                            )
                    display_values = last_smoothed
                else:
                    display_values = flexion_values

                # Assessment mode: collect samples
                assessment_info: Optional[Dict] = None
                if not assessment_mode:
                    assessment_info = None
                if assessment_mode and not assessment_complete:
                    current_time = time.time()
                    if assessment_start_time is None:
                        assessment_start_time = current_time
                    
                    elapsed = current_time - assessment_start_time
                    if elapsed < args.assessment_duration:
                        # Collect sample
                        for joint in display_values:
                            assessment_samples[joint].append(display_values[joint])
                        
                        # Compute running averages for display
                        running_avg = {
                            joint: np.mean(assessment_samples[joint]) if assessment_samples[joint] else display_values[joint]
                            for joint in display_values
                        }
                        assessment_info = {
                            "collecting": True,
                            "elapsed": elapsed,
                            "duration": args.assessment_duration,
                            "samples": len(assessment_samples['hip']),
                            "avg_values": running_avg,
                        }
                    else:
                        # Assessment complete - compute averages
                        assessment_complete = True
                        avg_values = {
                            joint: np.mean(assessment_samples[joint]) if assessment_samples[joint] else 0.0
                            for joint in assessment_samples
                        }
                        # Evaluate final assessment
                        final_feedback = {
                            joint: evaluate_joint_range(joint, avg_values[joint], active_phases[joint], tolerances[joint])
                            for joint in avg_values
                        }
                        # Print final assessment to console
                        print("\n" + "="*60)
                        print(ascii_pl("OCENA KOŃCOWA CHODU"))
                        print("="*60)
                        print(ascii_pl(f"Czas pomiaru: {args.assessment_duration:.1f} sekund"))
                        print(ascii_pl(f"Zebrane próbki: {len(assessment_samples['hip'])}"))
                        print("-"*60)
                        all_ok = True
                        for joint in ["hip", "knee", "ankle"]:
                            fb = final_feedback[joint]
                            status = ascii_pl("✓ OK") if fb.ok else ascii_pl("✗ POZA ZAKRESEM")
                            print(ascii_pl(f"{fb.label}: {avg_values[joint]:.1f}° (cel: {fb.range_values[0]:.0f}-{fb.range_values[1]:.0f}°) - {status}"))
                            if not fb.ok:
                                all_ok = False
                                print(ascii_pl(f"  → {fb.hint}"))
                        print("-"*60)
                        if all_ok:
                            print(ascii_pl("WYNIK: Chód jest POPRAWNY ✓"))
                        else:
                            print(ascii_pl("WYNIK: Chód wymaga korekty ✗"))
                        print("="*60 + "\n")
                        
                        assessment_info = {
                            "complete": True,
                            "all_ok": all_ok,
                        }
                        
                        # Use averages for display
                        display_values = avg_values
                elif assessment_complete:
                    # Show final results
                    avg_values = {
                        joint: np.mean(assessment_samples[joint]) if assessment_samples[joint] else display_values[joint]
                        for joint in display_values
                    }
                    display_values = avg_values
                    final_feedback = {
                        joint: evaluate_joint_range(joint, avg_values[joint], active_phases[joint], tolerances[joint])
                        for joint in avg_values
                    }
                    all_ok = all(fb.ok for fb in final_feedback.values())
                    assessment_info = {
                        "complete": True,
                        "all_ok": all_ok,
                    }

                joint_feedback = {
                    joint: evaluate_joint_range(joint, display_values[joint], active_phases[joint], tolerances[joint])
                    for joint in display_values
                }

                h, w, _ = image.shape
                for joint, value in display_values.items():
                    anchor_px = tuple(np.multiply(anchors[joint], [w, h]).astype(int))
                    cv2.putText(
                        image,
                        ascii_pl(f"{joint_feedback[joint].label} {value:.1f} stopni"),
                        anchor_px,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        joint_feedback[joint].color,
                        2,
                        cv2.LINE_AA,
                    )

                draw_feedback_panel(image, joint_feedback, assessment_info)

                if log_writer:
                    log_writer.writerow(
                        [
                            f"{time.time():.3f}",
                            f"{display_values['hip']:.3f}",
                            f"{display_values['knee']:.3f}",
                            f"{display_values['ankle']:.3f}",
                        ]
                    )
            else:
                cv2.putText(
                    image,
                    ascii_pl("Brak sylwetki"),
                    (10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )

            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
            )

            cv2.imshow(ascii_pl("Analiza chodu"), image)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break

    cap.release()
    if log_file:
        log_file.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


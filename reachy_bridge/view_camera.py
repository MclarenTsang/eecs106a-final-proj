"""Show camera images received from the Reachy bridge."""

import socket

import cv2
import numpy as np

import protocol


def main():
    print("Connecting to Reachy...")

    try:
        with socket.create_connection(
            ("reachy-mini.local", protocol.PORT), timeout=15
        ) as conn:
            conn.settimeout(60)
            print("Connected! Press q in the camera window to quit.")

            while True:
                header, payload = protocol.receive(conn)

                if header["type"] != "frame":
                    continue

                image_bytes = np.frombuffer(payload, dtype=np.uint8)
                frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

                if frame is None:
                    continue

                cv2.imshow("Reachy camera", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except (OSError, ConnectionError) as error:
        print("Camera connection ended:", error)

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
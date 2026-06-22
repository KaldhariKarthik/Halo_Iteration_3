import serial
import time

ser = serial.Serial('/dev/ttyACM0', 9600, timeout=1, dsrdtr=False)
ser.dtr = False
ser.rts = False
time.sleep(4)  # wait for ESP32 boot

print("Connected. Enter commands: A S R M 1 2 3 4 H L Q(quit)")

while True:
    cmd = input("> ").strip().upper()
    if cmd == 'Q':
        break
    if cmd:
        ser.write(cmd[0].encode())
        time.sleep(0.1)
        while ser.in_waiting:
            print(ser.readline().decode('utf-8').strip())

ser.close()
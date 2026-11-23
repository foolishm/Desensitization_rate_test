# -*- coding: utf-8 -*-
import os

src = r"E:\Users\Administrator\Desktop\Desensitization_rate_test\plate_data_tool\dataset\images\train\merged_plates_000031.jpg"
dst = r"E:\Users\Administrator\Desktop\Desensitization_rate_test\plate_data_tool\dataset\images\val\merged_plates_000031.jpg"
print("open", flush=True)
handle = open(src, "rb")
handle.read(16)
handle.close()
print("replace", flush=True)
os.replace(src, dst)
print("done", os.path.isfile(dst), flush=True)

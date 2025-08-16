# deepstream_lpr_logger.py
import pyds
import gi, time, sqlite3, csv
gi.require_version('Gst', '1.0')
from gi.repository import Gst

# --- simple storage (SQLite + CSV) ---
conn = sqlite3.connect('plates.db')
cur = conn.cursor()
cur.execute("""CREATE TABLE IF NOT EXISTS plates(
  ts TEXT, plate TEXT, source TEXT
)""")
csv_file = open('plates.csv', 'a', newline=''); csv_writer = csv.writer(csv_file)

def save_plate(plate_text, source="cam0"):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    cur.execute("INSERT INTO plates VALUES(?,?,?)", (ts, plate_text, source))
    conn.commit()
    csv_writer.writerow([ts, plate_text, source]); csv_file.flush()
    print(f"[{ts}] {plate_text}")

# --- probe callback on the sink pad where OCR meta is attached ---
def osd_sink_pad_buffer_probe(pad, info, u_data):
    frame_meta_list = pyds.gst_buffer_get_nvds_batch_meta(hash(info.get_buffer())).frame_meta_list
    while frame_meta_list is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(frame_meta_list.data)
        except StopIteration:
            break
        obj_meta_list = frame_meta.obj_meta_list
        while obj_meta_list is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(obj_meta_list.data)
            except StopIteration:
                break
            # OCR result usually in classifier/secondary user meta
            l_user = obj_meta.obj_user_meta_list
            while l_user is not None:
                try:
                    user_meta = pyds.NvDsUserMeta.cast(l_user.data)
                except StopIteration:
                    break
                if user_meta and user_meta.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
                    # some samples put raw tensor; the LPR sample attaches parsed text via classifier meta:
                    pass
                if user_meta and user_meta.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_CLASSIFIER_META:
                    cls_meta = pyds.NvDsClassifierMeta.cast(user_meta.user_meta_data)
                    label_info = cls_meta.label_info_list
                    while label_info is not None:
                        try:
                            lbl = pyds.NvDsLabelInfo.cast(label_info.data)
                        except StopIteration:
                            break
                        if lbl and lbl.result_label:
                            save_plate(lbl.result_label, source=f"src{frame_meta.source_id}")
                        label_info = label_info.next
                l_user = l_user.next
            obj_meta_list = obj_meta_list.next
        frame_meta_list = frame_meta_list.next
    return Gst.PadProbeReturn.OK

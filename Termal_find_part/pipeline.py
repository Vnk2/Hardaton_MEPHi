"""Обработка пары кадров и экспорт. Не зависит от GUI и нейросети."""
from datetime import datetime, timezone
from pathlib import Path
import json
import cv2
import numpy as np
from Termal_find_part.hotspots import find_hotspots
from Termal_find_part.contours import find_heated_boards
from Termal_find_part.transform import transform_hotspots
from Termal_find_part.crop import crop_board
from Termal_find_part.coordinates import pixels_to_meters
from Termal_find_part.image_io import write_image


def process_frame(rgb, ir, H, metric=None, padding=10):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or ir.ndim != 2:
        raise ValueError('Ожидаются BGR и одноканальный ИК')
    if rgb.dtype != np.uint8 or ir.dtype != np.uint8:
        raise ValueError('Ожидаются 8-битные кадры')
    if padding < 0:
        raise ValueError('padding должен быть неотрицательным')
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3,3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        raise ValueError('Некорректная гомография')
    points, mask = find_hotspots(ir)
    contours, edges = find_heated_boards(ir, points)
    projected_points = transform_hotspots(points, H)
    result = rgb.copy()
    ir_view = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
    h, w = rgb.shape[:2]
    frame = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    boards, rejected, heat = [], [], []
    hits = [[] for _ in points]

    def in_frame(p):
        return bool(np.isfinite(p).all() and 0 <= p[0] < w and 0 <= p[1] < h)

    for i, contour in enumerate(contours, 1):
        ids = [j for j,p in enumerate(points,1)
               if cv2.pointPolygonTest(contour, tuple(map(float,p)), False) >= 0]
        for j in ids:
            hits[j-1].append(i)
        cv2.polylines(ir_view, [np.rint(contour).astype(np.int32)], True, (0,255,0), 1)
        q = transform_hotspots(contour.reshape(-1,2), H)
        item = dict(board_id=i, hotspot_ids=ids, contour_ir=contour.reshape(-1,2).tolist())
        # Контур, пересекающий горизонт проективного преобразования, недостоверен.
        H_norm = H / np.linalg.norm(H)
        den = np.column_stack((contour.reshape(-1,2), np.ones(len(contour)))) @ H_norm[2]
        if not np.isfinite(q).all() or (den.min() <= 0 <= den.max()) or np.max(np.abs(q)) > 1e7:
            rejected.append(dict(item, reason='invalid_projection'))
            continue
        item['contour_rgb'] = q.tolist()
        q32 = np.float32(q)
        area = cv2.contourArea(q32)
        overlap, clipped = cv2.intersectConvexConvex(q32, frame)
        if area <= 0 or clipped is None or overlap <= 0:
            rejected.append(dict(item, reason='outside_rgb'))
            continue
        full = all(in_frame(p) for p in q)
        # При частичном выходе сохраняем видимую часть, но отмечаем неполный кадр.
        visible = q32 if full else clipped.reshape(-1,2)
        crop = crop_board(rgb, visible, padding)
        if crop is None or crop.size == 0:
            rejected.append(dict(item, reason='empty_crop'))
            continue
        x,y,bw,bh = cv2.boundingRect(visible)
        x1,y1 = max(0,x-padding),max(0,y-padding)
        x2,y2 = min(w,x+bw+padding),min(h,y+bh+padding)
        # Центр именно контура платы, не отдельного горячего пятна.
        moments = cv2.moments(q32)
        if abs(moments['m00']) < 1e-9:
            rejected.append(dict(item, reason='degenerate_contour'))
            continue
        cx,cy = moments['m10']/moments['m00'], moments['m01']/moments['m00']
        X,Y = pixels_to_meters(cx,cy,metric)
        boards.append(dict(item, status='candidate' if full else 'partial',
                           center_rgb_xy=[cx,cy], x_m=X,y_m=Y,
                           bbox_rgb_xywh=[x1,y1,x2-x1,y2-y1],
                           image_bgr=crop))
        color = (0,0,255) if full else (0,165,255)
        polygon = np.rint(visible).astype(np.int32)
        cv2.polylines(result,[polygon],True,color,3)
        cv2.putText(result,f'Board {i}',(x1,max(20,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,color,2,cv2.LINE_AA)

    for j,(p,q) in enumerate(zip(points,projected_points),1):
        color = (0,0,255) if hits[j-1] else (0,165,255)
        cv2.drawMarker(ir_view,tuple(np.rint(p).astype(int)),color,cv2.MARKER_CROSS,8,1)
        heat.append(dict(hotspot_id=j,ir_xy=p.tolist(),
                         rgb_xy=q.tolist() if np.isfinite(q).all() else None,
                         board_ids=hits[j-1]))
    return dict(schema_version=1, rgb_size_wh=[w,h],ir_size_wh=[ir.shape[1],ir.shape[0]],
                metric_available=metric is not None, boards=boards, rejected_boards=rejected,
                hotspots=heat, result_image=result,
                debug={'mask.png':mask,'edges.png':edges,'ir_detected.png':ir_view})


def save_result(data, root):
    now = datetime.now(timezone.utc)
    output = Path(root)/now.strftime('%Y%m%dT%H%M%S_%fZ')
    (output/'boards').mkdir(parents=True)
    (output/'debug').mkdir()
    records = []
    for board in data['boards']:
        record = {k:v for k,v in board.items() if k != 'image_bgr'}
        rel = f"boards/board_{board['board_id']:03d}.png"
        write_image(output/rel,board['image_bgr'])
        record['image_path'] = rel
        records.append(record)
    write_image(output/'result.png',data['result_image'])
    for name,image in data['debug'].items():
        write_image(output/'debug'/name,image)
    manifest = {k:v for k,v in data.items() if k not in ('boards','result_image','debug')}
    manifest.update(boards=records,board_count=len(records),hotspot_count=len(data['hotspots']),
                    candidate_count=len(records)+len(data['rejected_boards']),
                    complete_board_count=sum(b['status']=='candidate' for b in records),
                    result_image_path='result.png', created_at=now.isoformat(),run_id=output.name,
                    unmatched_hotspot_ids=[p['hotspot_id'] for p in data['hotspots'] if not p['board_ids']])
    temp = output/'result.json.tmp'
    temp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(output/'result.json')
    return output

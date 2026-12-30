"""Render recorded stages lazily, in source cue coordinates, without model calls."""


def render(source, phase):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from .detection_audit import _person_color
    from .detection_masks import paint_mask
    from .detection_body_mesh import COLORS, draw
    from .detection_sweep import _wrap
    from .person_audit import _draw
    from .detection_point_hover import draw_rejected

    font = ImageFont.load_default()
    width = max(source.width, 640)
    lines = [phase.title, 'White rings: positive prompts. Red crosses: negative prompts. '
             'Dashed masks: rejected. Gray hollow points: filtered (hover for details). '
             'Raw points precede output quality filters.']
    if phase.title.startswith('Contact Mesh'):
        lines = [phase.title]
        if any(p.projection is not None for p in phase.people):
            lines.append('Cyan shows the projected body. Purple shows the final mask when available.')
        if any(p.limb_gaps for p in phase.people):
            lines.append('Red lines mark measured limb segments with gaps in the mask.')
    elif any(p.mesh is not None for p in phase.people):
        lines = [phase.title, 'Cyan and amber show fitted bodies. Edges are sampled from projected triangles.']
        if any(p.alignment for p in phase.people):
            lines.append('White rings mark measured joints. Pink dots mark projected joints.')
    lines += [f'{person.label}: {person.note}' for person in phase.people if person.note and person.note not in phase.title]
    lines = _wrap(lines, font, width - 16)
    line_height = font.getbbox('Ag')[3] - font.getbbox('Ag')[1] + 6
    output = Image.new('RGB', (width, source.height + 12 + len(lines) * line_height), (24, 24, 24))
    with source.convert('RGB') as overlay:
        for i, person in enumerate(phase.people):
            if person.mesh is not None:
                draw(overlay, person.mesh, COLORS[i])
            if person.mask is not None:
                shape, packed = person.mask
                pixels = np.unpackbits(np.frombuffer(packed, dtype=np.uint8),
                                       count=shape[0]*shape[1]).reshape(shape).astype(bool)
                paint_mask(overlay, pixels, _person_color(i), opacity=.25, rejected=person.rejected)
            if person.projection is not None:
                import cv2
                shape, packed = person.projection
                plane = np.unpackbits(np.frombuffer(packed, np.uint8), count=shape[0]*shape[1]).reshape(shape)
                scaled = cv2.resize(plane, source.size, interpolation=cv2.INTER_NEAREST)
                paint_mask(overlay, scaled.astype(bool), COLORS[0], opacity=.12)
        painter = ImageDraw.Draw(overlay)
        for i, person in enumerate(phase.people):
            color = COLORS[i] if person.mesh is not None else _person_color(i)
            _draw(overlay, person.bounds, person.points, box_color=color, point_color=color)
            for segment in person.limb_gaps:
                painter.line(segment, fill=(255, 70, 70), width=3)
            for (x, y), (u, v) in person.alignment:
                painter.line((x, y, u, v), fill=(253, 140, 212), width=2)
                painter.ellipse((u-2, v-2, u+2, v+2), fill=(255, 75, 181))
                painter.ellipse((x-4, y-4, x+4, y+4), outline='white', width=2)
            for x, y in person.positive:
                painter.ellipse((x-5, y-5, x+5, y+5), outline='white', width=2)
            for x, y in person.negative:
                painter.line((x-5, y-5, x+5, y+5), fill=(255, 70, 70), width=2)
                painter.line((x-5, y+5, x+5, y-5), fill=(255, 70, 70), width=2)
            x, y = person.bounds[:2]
            painter.text((max(0, x+2), max(0, y+2)), person.label, fill=color,
                         stroke_width=1, stroke_fill='black')
        draw_rejected(overlay, phase.people, source.size)
        output.paste(overlay)
    painter = ImageDraw.Draw(output)
    for i, line in enumerate(lines):
        painter.text((8, source.height+6+i*line_height), line, font=font, fill=(240, 240, 240))
    return output

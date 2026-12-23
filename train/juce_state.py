"""Read and replace a JUCE-hosted VST3 plugin's component state (pedalboard raw_state)."""
import re
import struct

CH = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
IDX = {c: i for i, c in enumerate(CH)}


def jdec(s):
    """juce::MemoryBlock::fromBase64Encoding ("<size>.<6-bit chars, LSB first>")."""
    n, _, body = s.partition(".")
    n = int(n)
    out = bytearray(n)
    pos = 0
    for c in body:
        v = IDX[c]
        for k in range(6):
            if pos < n * 8 and (v >> k) & 1:
                out[pos >> 3] |= 1 << (pos & 7)
            pos += 1
    return bytes(out)


def jenc(b):
    nbits = len(b) * 8
    out = []
    for i in range((nbits + 5) // 6):
        v = 0
        for k in range(6):
            p = i * 6 + k
            if p < nbits and (b[p >> 3] >> (p & 7)) & 1:
                v |= 1 << k
        out.append(CH[v])
    return f"{len(b)}." + "".join(out)


def _xml(pl):
    return pl.raw_state[8:].rstrip(b"\x00").decode()


def get_component(pl):
    return jdec(re.search(r"<IComponent>(.*?)</IComponent>", _xml(pl), re.S).group(1))


def set_component(pl, data):
    xml = re.sub(r"<IComponent>.*?</IComponent>",
                 lambda m: "<IComponent>" + jenc(data) + "</IComponent>", _xml(pl), flags=re.S)
    body = xml.encode() + b"\x00"
    pl.raw_state = b"VC2!" + struct.pack("<I", len(body)) + body

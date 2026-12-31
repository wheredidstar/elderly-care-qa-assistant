# -*- coding: utf-8 -*-
"""日期解析与范围校验（设计 6.3 算法（二）：日期解析算法）。

支持：今天／明天／后天／大后天；本周X／这周X／下周X／周X／星期X／礼拜X；
M月D日（号）；YYYY-MM-DD。返回 date 对象，失败抛 DateError（带中文原因）。
"""
import re
from datetime import date, timedelta

from . import config as C

_CN_NUM = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10}


class DateError(ValueError):
    def __init__(self, message, code='INVALID_DATE'):
        super().__init__(message)
        self.code = code


def _weekday(text):
    """'一'..'日/天' -> 1..7"""
    return C.CN_WEEKDAYS.get(text)


def _in_range(d, today, min_offset=0, max_offset=C.DATE_RANGE_DAYS):
    if d < today + timedelta(days=min_offset):
        raise DateError('日期 %s 早于今天（%s）' % (d.isoformat(), today.isoformat()), 'DATE_OUT_OF_RANGE')
    if d > today + timedelta(days=max_offset):
        raise DateError('日期 %s 超出可办理范围：只能是今天（%s）起 %d 天内' % (
            d.isoformat(), today.isoformat(), max_offset), 'DATE_OUT_OF_RANGE')
    return d


def find_date(text, today, check_range=True):
    """在一段文本里找出第一个日期表达；找不到返回 None。"""
    if not text:
        return None
    s = str(text).strip()

    # 1) YYYY-MM-DD / YYYY/M/D / YYYY.M.D
    m = re.search(r'(\d{4})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})\s*[日号]?', s)
    if m:
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            raise DateError('日期 %s 不是合法的年月日' % m.group(0))
        return _in_range(d, today) if check_range else d

    # 2) M月D日 / M月D号
    m = re.search(r'(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]?', s)
    if m:
        month, day = int(m.group(1)), int(m.group(2))
        year = today.year
        try:
            d = date(year, month, day)
        except ValueError:
            raise DateError('日期 %d月%d日 不是合法的日期' % (month, day))
        if d < today:          # 早于今天则取下一年（设计 6.3 二.3）
            try:
                d = date(year + 1, month, day)
            except ValueError:
                raise DateError('日期 %d月%d日 不是合法的日期' % (month, day))
        return _in_range(d, today) if check_range else d

    # 3) 今天／明天／后天／大后天（先匹配长的）
    for word, off in (('大后天', 3), ('后天', 2), ('明天', 1), ('今天', 0)):
        if word in s:
            d = today + timedelta(days=off)
            return _in_range(d, today) if check_range else d

    # 4) 下周X / 本周X / 这周X / 周X / 星期X / 礼拜X
    m = re.search(r'(下下|下|本|这)?(?:周|星期|礼拜)([一二三四五六日天])', s)
    if m:
        prefix, wd = m.group(1) or '', _weekday(m.group(2))
        monday = today - timedelta(days=today.weekday())
        if prefix == '下下':
            d = monday + timedelta(days=14 + wd - 1)
        elif prefix == '下':
            d = monday + timedelta(days=7 + wd - 1)
        else:  # 本周／这周／不带前缀
            d = monday + timedelta(days=wd - 1)
            if d < today:      # 本周按周一起点，已过今天则顺延一周
                d += timedelta(days=7)
        return _in_range(d, today) if check_range else d

    return None


def parse_date(text, today, check_range=True):
    d = find_date(text, today, check_range=check_range)
    if d is None:
        raise DateError('无法识别日期“%s”，请写成 2027-01-06 这样的格式' % (text or ''))
    return d


def date_table(today):
    """给系统提示词用的日期对照表：今天～大后天、本周、下周。"""
    names = {0: '今天', 1: '明天', 2: '后天', 3: '大后天'}
    near = []
    for i in range(0, 4):
        d = today + timedelta(days=i)
        near.append('%s %s（%s）' % (names[i], d.isoformat(), C.WEEKDAYS[d.weekday()]))
    monday = today - timedelta(days=today.weekday())
    next_monday = monday + timedelta(days=7)
    next_week = []
    for i in range(7):
        d = next_monday + timedelta(days=i)
        next_week.append('下周%s %s（%s）' % ('一二三四五六日'[i], d.isoformat(), C.WEEKDAYS[d.weekday()]))
    return '；'.join(near) + '；' + '，'.join(next_week)

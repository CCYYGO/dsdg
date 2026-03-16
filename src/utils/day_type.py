import datetime
import chinese_calendar

def generate_day_type(date):
    """
    基于 chinese_calendar 库生成日期类型特征
    
    规则：
    1. 调休日: 0 (本应是周末但需要上班)
    2. 周一至周日: 1-7 (普通工作日或普通休息日)
    3. 法定节假日: 元旦(8), 春节(9), 清明(10), 劳动(11), 端午(12), 中秋(13), 国庆(14)
    4. 春节特殊时段: 春节前一周(15), 春节假期后一周(16)
    
    优先级：法定节假日 > 调休日 > 春节前后 > 普通星期
    """
    # 统一转换日期格式
    if isinstance(date, str):
        date = datetime.datetime.strptime(date, '%Y-%m-%d').date()
    elif isinstance(date, datetime.datetime):
        date = date.date()

    # 获取日期详情
    # is_hld: 只有这一天【确实在放假】时才为 True
    # h_name: 该日期所属的节假日英文名
    try:
        is_hld, h_name = chinese_calendar.get_holiday_detail(date)
    except NotImplementedError:
        is_hld, h_name = False, None

    weekday = date.weekday()  # 0=周一, 6=周日

    # 1. 优先级最高：法定节假日【放假期间】 (8-14)
    holiday_map = {
        chinese_calendar.Holiday.new_years_day.value: 8,      # 元旦
        chinese_calendar.Holiday.spring_festival.value: 9,    # 春节
        chinese_calendar.Holiday.tomb_sweeping_day.value: 10, # 清明
        chinese_calendar.Holiday.labour_day.value: 11,        # 劳动
        chinese_calendar.Holiday.dragon_boat_festival.value: 12, # 端午
        chinese_calendar.Holiday.mid_autumn_festival.value: 13,  # 中秋
        chinese_calendar.Holiday.national_day.value: 14,      # 国庆
    }
    
    if is_hld and h_name in holiday_map:
        return holiday_map[h_name]

    # 2. 优先级第二：调休日 (0)
    # 本应是周末(5,6)但需要上班(is_workday=True)
    try:
        if chinese_calendar.is_workday(date) and weekday >= 5:
            return 0
    except NotImplementedError:
        pass

    # 3. 优先级第三：春节前/后判断 (15, 16)
    # 探测时必须确保探测到的是“正在放假”的春节
    # 向后检索7天：春节前一周
    for i in range(1, 8):
        check_date = date + datetime.timedelta(days=i)
        try:
            is_hld_c, name_c = chinese_calendar.get_holiday_detail(check_date)
            if is_hld_c and name_c == chinese_calendar.Holiday.spring_festival.value:
                return 15
        except NotImplementedError:
            break
            
    # 向前检索7天：春节假期后一周
    for i in range(1, 8):
        check_date = date - datetime.timedelta(days=i)
        try:
            is_hld_c, name_c = chinese_calendar.get_holiday_detail(check_date)
            if is_hld_c and name_c == chinese_calendar.Holiday.spring_festival.value:
                return 16
        except NotImplementedError:
            break

    # 4. 优先级最低：普通星期判断 (1-7)
    return weekday + 1

# 示例测试
if __name__ == "__main__":
    test_dates = [
        "2026-01-04", # 元旦调休补班 (应为 0)
        "2026-02-17", # 春节当天 (应为 9)
        "2026-02-25", # 春节假后第三天 (应为 16)
        "2026-02-28", # 春节调休补班 (应为 0)
        "2026-05-01", # 劳动节 (应为 11)
        "2026-05-10", # 普通周日 (应为 7)
    ]
    
    for d in test_dates:
        print(f"日期: {d}, 类型代码: {generate_day_type(d)}")
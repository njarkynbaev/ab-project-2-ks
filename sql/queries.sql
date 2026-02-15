-- Project 2 (Variant 2) — SQL part (ClickHouse)
-- Автор: <your name>
--
-- Таблицы:
--   peas(st_id, timest, correct, subject)
--   studs(st_id, test_grp)
--   final_project_check(st_id, sale_time, money, subject)

--------------------------------------------------------------------------------
-- 2.1 Очень усердные ученики (март 2020)
--
-- Определение:
-- "Очень усердный" — ученик, который хотя бы один раз за месяц
-- правильно решил 20 "горошин" за час.
--
-- В этом решении трактуем "за час" как календарный час (toStartOfHour).
--------------------------------------------------------------------------------

SELECT uniqExact(st_id) AS diligent_students_cnt
FROM
(
    SELECT
        st_id
    FROM default.peas
    WHERE timest >= toDateTime('2020-03-01 00:00:00')
      AND timest <  toDateTime('2020-04-01 00:00:00')
      AND correct = 1
    GROUP BY
        st_id,
        toStartOfHour(timest)
    HAVING count() >= 20
);

--------------------------------------------------------------------------------
-- 2.2 Оптимизация воронки — метрики по группам (одним запросом)
--
-- Нужно выгрузить по каждой группе test_grp:
--   ARPU
--   ARPAU
--   CR в покупку
--   CR активного пользователя в покупку
--   CR пользователя из активности по math -> покупку курса по math
--
-- Важно:
-- 1) peas и final_project_check содержат много строк на одного ученика, поэтому
--    сначала агрегируем до уровня ученика (флаги активности/покупки + выручка),
--    а потом уже джойним к studs.
-- 2) lowerUTF8(subject) = 'math' — чтобы не зависеть от регистра.
--------------------------------------------------------------------------------

WITH
    pay AS
    (
        SELECT
            st_id,
            sum(money) AS revenue,
            max(lowerUTF8(subject) = 'math') AS is_math_payer
        FROM default.final_project_check
        GROUP BY st_id
    ),
    act AS
    (
        -- Если активность должна учитывать только правильные решения, добавьте:
        -- WHERE correct = 1
        SELECT
            st_id,
            1 AS is_active,
            max(lowerUTF8(subject) = 'math') AS is_math_active
        FROM default.peas
        GROUP BY st_id
    )
SELECT
    s.test_grp,

    -- ARPU = revenue / users
    round(sum(ifNull(pay.revenue, 0)) / count(), 2) AS ARPU,

    -- ARPAU = revenue / active_users
    round(sum(ifNull(pay.revenue, 0)) / nullIf(countIf(act.is_active = 1), 0), 2) AS ARPAU,

    -- CR_purchase = buyers / users
    round(countIf(pay.revenue > 0) / count(), 4) AS CR_purchase,

    -- CR active -> purchase = buyers среди active / active
    round(
        countIf(act.is_active = 1 AND pay.revenue > 0) / nullIf(countIf(act.is_active = 1), 0),
        4
    ) AS CR_active_to_purchase,

    -- CR math-active -> math purchase
    round(
        countIf(act.is_math_active = 1 AND pay.is_math_payer = 1) / nullIf(countIf(act.is_math_active = 1), 0),
        4
    ) AS CR_math_active_to_math_purchase

FROM default.studs AS s
LEFT JOIN pay ON s.st_id = pay.st_id
LEFT JOIN act ON s.st_id = act.st_id
GROUP BY s.test_grp
ORDER BY s.test_grp;

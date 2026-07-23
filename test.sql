with monthly as 
(   select 
    advertiser_id,
    date_trunc('month', date) as month,
    sum(delivered_revenue) as delivered_revenue
    from fact_ad_revenue
    group by 1,2

)
,
with prev_month as (
    select
    advertiser_id,
    month,
    delivered_revenue as revenue,
    nullif(lag(delivered_revenue) over(partition by advertiser_id order by  month),0) as prev_month_revenue
    from monthly
)
select r.advertiser_id,
    a.advertiser_name,
    r.month,
    prev_month_revenue,
    revenue,
    round((revenue - prev_month_revenue)*100.0/nullif(prev_month_revenue, 0),2)as revenue_change
    from prev_month r
    left join dim_advertiser a on r.advertiser_id = a.advertiser
    order by revenue desc
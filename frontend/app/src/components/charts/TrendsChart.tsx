'use client';

import type { TrendResponse } from '@/api/stats';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent } from '@/components/ui/chart';
import { cn } from '@/lib/utils';
import { addDays, format, isAfter } from 'date-fns';
import { ReactNode, useMemo } from 'react';
import { Bar, BarChart, CartesianGrid, XAxis } from 'recharts';

type Dimension<T> = Exclude<string & keyof T, 'date'>;
type SeriesConfig<T> = Record<Dimension<T>, { label: string, color: string }>;

export function prepareTrendChart<T extends { date: Date }> (
  data: TrendResponse<T>, dimensions: Dimension<T>[], config: SeriesConfig<T>,
) {
  // Labels can be stored origin strings. Recharts data keys and CSS keys are internal.
  const series = dimensions.map((dimension, index) => ({
    dimension, id: `series-${index}`, ...config[dimension],
  }));
  const chartConfig = Object.fromEntries(series.map(item => [item.id, { label: item.label, color: item.color }]));
  const byDate = new Map(data.values.map(row => [String(row.date), row]));
  const chartData = [];
  for (let date = data.start_date; !isAfter(date, data.end_date); date = addDays(date, 1)) {
    const row = byDate.get(String(date));
    const values = Object.fromEntries(series.map(({ id, dimension }) => [
      id, row && Object.prototype.hasOwnProperty.call(row, dimension) ? row[dimension] : undefined,
    ]));
    chartData.push({ ...values, date: format(date, 'yyyy-MM-dd') });
  }
  return { chartData, chartConfig, series };
}

export function TrendsChart<T extends { date: Date }> ({
  className,
  title,
  description,
  data,
  dimensions,
  config,
}: {
  className?: string,
  title: ReactNode,
  description: ReactNode,
  data: TrendResponse<T>,
  dimensions: Dimension<T>[],
  config: SeriesConfig<T>
}) {
  const { chartData, chartConfig, series } = useMemo(
    () => prepareTrendChart(data, dimensions, config), [data, dimensions, config],
  );

  return (
    <Card className={cn('size-full', className)}>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        <CardDescription>
          {description}
        </CardDescription>
      </CardHeader>
      <CardContent style={{ height: 320 }}>
        <ChartContainer className="size-full" config={chartConfig}>
          <BarChart
            accessibilityLayer
            data={chartData}
            margin={{
              left: 12,
              right: 12,
            }}
          >
            <CartesianGrid vertical={false} />
            <XAxis
              dataKey="date"
              type="category"
              tickLine={false}
              axisLine={false}
              tickMargin={8}
            />
            <ChartTooltip
              cursor={false}

              content={<ChartTooltipContent indicator="dot" />}
            />
            <ChartLegend content={<ChartLegendContent />} />
            {series.map(({ id, color }) => (
              <Bar
                key={id}
                dataKey={id}
                fill={color}
                stackId="value"
              />
            ))}
          </BarChart>
        </ChartContainer>
      </CardContent>
      {/*<CardFooter>*/}
      {/*  <div className="flex w-full items-start gap-2 text-sm">*/}
      {/*    <div className="grid gap-2">*/}
      {/*      <div className="flex items-center gap-2 font-medium leading-none">*/}
      {/*        Trending up by 5.2% this month <TrendingUp className="h-4 w-4" />*/}
      {/*      </div>*/}
      {/*      <div className="flex items-center gap-2 leading-none text-muted-foreground">*/}
      {/*        January - June 2024*/}
      {/*      </div>*/}
      {/*    </div>*/}
      {/*  </div>*/}
      {/*</CardFooter>*/}
    </Card>
  );
}

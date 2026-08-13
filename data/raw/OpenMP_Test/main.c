#include <stdio.h>
#include <omp.h>
int main()
{
 int N,i,j,k;
 printf("Enter Matrix Size : ");
 scanf("%d",&N);
 int A[N][N],B[N][N],C[N][N];
 for(i=0;i<N;i++)
 for(j=0;j<N;j++)
 {
 A[i][j]=1;
 B[i][j]=1;
 C[i][j]=0;
 }
 double start=omp_get_wtime();
 for(i=0;i<N;i++)
 {
 for(j=0;j<N;j++)
 {
 for(k=0;k<N;k++)
 {
 C[i][j]+=A[i][k]*B[k][j];
 }
 }
 }
 double end=omp_get_wtime();
 printf("Execution Time = %f Seconds\n",end-start);
 return 0;
}